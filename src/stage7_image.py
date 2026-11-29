"""H4 (image to product), declared in config ``v2_study.h4`` before any run.

Part A, image domain. RFI-Patch RFI-1 (one copied interference pattern: the
same azimuth block in every file), the frozen test scenes of the baseline run
(s3, third), every RFI-affected azimuth line at SIR 0, -10, -20 and -30 dB,
in the baseline's 512 x 512 magnitude STFT maps. Suppressors: the baseline
U-Net (committed epoch-100 checkpoint, FP32 on CPU; an implementation
replication, not a reproduction of the paper), a classical STFT mask (no
network), the v1 rolling z-score and the oracle as line fills, and the
selected stronger detector (not applicable: it needs station features).
Metrics: the authors' 8-bit map PSNR and SSIM, and the residual interference
power before and after; the power reduction factor r(SIR).

Part B, bridge. Variant M2_<suppressor>: the Stage 3 injection with the
linear excess scaled by r(SIR) (``run_bridge``); H4 test and the
descriptive rank correlation (``aggregate_bridge``).

The baseline code, data and checkpoint are read from a local folder outside
git (config ``v2_study.h4.local_dir``); nothing from it is committed.
"""

from __future__ import annotations

import json
import sys
import time
from collections import OrderedDict
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import rfi
from .config import load_config, path, rng
from .data import load_matchups
from .experiment import GZIP, SUM_COLS, evaluation_splits
from .fastops import derive_fast as derive
from .stage7_models import features, model_path, predict

NOTE = ("RFI-Patch holds one copied interference pattern (the same azimuth block in all 16 files); "
        "the U-Net run is an implementation replication of the baseline, not a reproduction of the paper")
IMAGE_SUPPRESSORS = ["unet_baseline", "stft_mask", "zscore_default", "oracle"]
M2_SUPPRESSORS = IMAGE_SUPPRESSORS


def h4_cfg() -> dict:
    return load_config()["v2_study"]["h4"]


def local_dir() -> Path:
    return Path(h4_cfg()["local_dir"]).expanduser()


def _baseline_modules():
    code = local_dir() / "code"
    for p in (str(code / "repro_magmap"), str(code)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from magmap import data as D
    from magmap import pipeline as P
    from magmap.metrics8 import map_metrics
    from magmap.stft import MapConfig, magnitude_maps
    return D, P, map_metrics, MapConfig, magnitude_maps


# --------------------------------------------------------------------------
# Part A: suppressors on RFI-Patch
# --------------------------------------------------------------------------

def stft_mask(m: np.ndarray, tau: float) -> tuple[np.ndarray, int]:
    """Classical mask: frequency rows with robust z of their dB power above tau
    are set to the median magnitude of the unflagged rows in each column."""
    pw = 10 * np.log10(np.maximum((m ** 2).mean(axis=1), 1e-300))
    med = np.median(pw)
    mad = 1.4826 * np.median(np.abs(pw - med))
    z = (pw - med) / max(mad, 1e-12)
    rows = z > tau
    if not rows.any() or rows.all():
        return m.copy(), int(rows.sum())
    out = m.copy()
    out[rows, :] = np.median(m[~rows, :], axis=0)[None, :]
    return out, int(rows.sum())


def line_flags_zscore(ss_k: np.ndarray) -> np.ndarray:
    """v1 rolling z-score on the series of azimuth lines (mean line power, dB)."""
    zd = load_config()["v2_study"]["detectors"]["zscore_default"]
    p = 10 * np.log10((np.abs(ss_k) ** 2).mean(axis=0))
    df = pd.DataFrame({"station_id": "slice", "t": np.arange(len(p)), "VV": p, "VH": p})
    return rfi.detect(df, tau=zd["tau"], w=zd["window"])["flag_VV"].to_numpy()


class LineMaps:
    """Unnormalized magnitude maps of single azimuth lines of one slice (cached)."""

    def __init__(self, ss_k, mcfg, magnitude_maps, size=64):
        self.ss_k, self.mcfg, self.mm = ss_k, mcfg, magnitude_maps
        self.cache: OrderedDict = OrderedDict()
        self.size = size

    def __call__(self, j: int) -> np.ndarray:
        if j not in self.cache:
            self.cache[j] = self.mm(self.ss_k[:, j][None], self.mcfg)[0]
            if len(self.cache) > self.size:
                self.cache.popitem(last=False)
        return self.cache[j]


def line_fill(j: int, flags: np.ndarray, maps: LineMaps, k: int) -> tuple[np.ndarray | None, bool]:
    """Fill of a flagged line: elementwise median of the maps of the previous
    k unflagged lines (None if the line is not flagged). Second value: True if
    no previous unflagged line exists (then the first k unflagged lines of the
    slice are used and the case is counted)."""
    if not flags[j]:
        return None, False
    prev = np.flatnonzero(~flags[:j])[-k:]
    fallback = len(prev) == 0
    if fallback:
        prev = np.flatnonzero(~flags)[:k]
    return np.median(np.stack([maps(i) for i in prev]), axis=0), fallback


def run_image(batch_size: int = 8, n_threads: int = 8, smoke: int | None = None):
    """Full run writes results; ``smoke=N`` processes N maps per group and writes nothing."""
    import torch

    D, P, map_metrics, MapConfig, magnitude_maps = _baseline_modules()
    from magmap import model as M

    torch.set_num_threads(n_threads)
    h4 = h4_cfg()
    run = local_dir() / "run"
    rc = json.load(open(run / "config_resolved.json"))
    cfg = rc["config"]
    ck = torch.load(run / "checkpoints" / "epoch_100.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == 100
    mcfg = MapConfig.from_dict(ck["map_config"])
    norm = ck["normalization"]
    model = M.build_unet(cfg["model"]["dim"]).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(memory_format=torch.channels_last)

    cwd = Path.cwd()
    import os
    os.chdir(local_dir() / "code")            # the baseline resolves its data paths from here
    try:
        idx = P.index_dataset(cfg)
        split = json.load(open(run / "split.json"))
        assert split["files"] == idx["split"]["files"]
        test = P.samples(cfg, idx, "test")
        assert [list(s) for s in test] == split["samples"]["test"]
        assert sorted({s[0].split("/")[-1] for s in test}) == sorted(h4["test_scenes"])
        store = D.SliceStore(idx["paths"])
    finally:
        os.chdir(cwd)
    kfill = load_config()["fill"]["k"]
    tau = h4["stft_mask"]["tau"]
    rows, flag_rows, t0 = [], [], time.time()
    groups: dict = {}
    for s in test:
        groups.setdefault((s[0], s[1]), []).append(s[2])
    done = 0
    for (fid, k), lines in groups.items():
        lines = lines[:smoke] if smoke else lines
        ss = store.get(fid)
        lf = {"zscore_default": line_flags_zscore(ss[k])}
        aff = np.zeros(ss.shape[2], bool)
        aff[D.affected_lines(ss, k)] = True
        lf["oracle"] = aff
        maps = LineMaps(ss[k], mcfg, magnitude_maps)
        for name, f in lf.items():
            flag_rows.append({"file_id": fid, "sir_db": D.LEVELS[k], "suppressor": name,
                              "lines_flagged": int(f.sum()), "flagged_in_block": int((f & aff).sum()),
                              "flagged_outside_block": int((f & ~aff).sum()),
                              "block_lines": int(aff.sum())})
        n_fallback = {n: 0 for n in lf}
        for b0 in range(0, len(lines), batch_size):
            js = lines[b0:b0 + batch_size]
            trip = [D.pair_maps(store, fid, k, j, mcfg, norm) for j in js]
            x = np.stack([t[0] for t in trip])
            with torch.inference_mode():
                xt = torch.from_numpy(x)[:, None].contiguous(memory_format=torch.channels_last)
                o = model(xt).float()[:, 0].numpy()
            for (xi, yi, sc), oi, j in zip(trip, o, js):
                est = {"unet_baseline": oi.astype(np.float64)}
                est["stft_mask"], n_rows = stft_mask(xi.astype(np.float64), tau)
                for name, f in lf.items():
                    filled, fb = line_fill(j, f, maps, kfill)
                    n_fallback[name] += int(fb)
                    est[name] = xi.astype(np.float64) if filled is None else filled / sc
                y64, x64 = yi.astype(np.float64), xi.astype(np.float64)
                mi = map_metrics(x64, y64)
                base = {"file_id": fid, "scene": fid.split("/")[-1], "level_index": k,
                        "sir_db": D.LEVELS[k], "line": int(j), "scale": float(sc),
                        "input_psnr": mi["psnr"], "input_ssim": mi["ssim"],
                        "res_before": float(((x64 - y64) ** 2).sum() * sc ** 2),
                        "clean_power": float((y64 ** 2).sum() * sc ** 2),
                        "stft_rows_flagged": n_rows}
                for name, e in est.items():
                    mo = map_metrics(e, y64)
                    rows.append({**base, "suppressor": name, "output_psnr": mo["psnr"],
                                 "output_ssim": mo["ssim"],
                                 "res_after": float(((e - y64) ** 2).sum() * sc ** 2)})
            done += len(js)
            if (b0 // batch_size) % 64 == 0:
                print(f"  {done}/{len(test)} maps, {time.time() - t0:.0f}s", flush=True)
        for name in lf:
            flag_rows[-len(lf) + list(lf).index(name)]["lines_without_previous_unflagged"] = n_fallback[name]
    per_map = pd.DataFrame(rows)
    if smoke:
        return per_map, pd.DataFrame(flag_rows)
    per_map.to_csv(path("processed") / "stage7_image_per_map.csv.gz", index=False, compression=GZIP)
    flags = pd.DataFrame(flag_rows)
    return summarize_image(per_map, flags)


def summarize_image(per_map: pd.DataFrame, flags: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Replication check against the stored GPU evaluation of the same checkpoint.
    stored = pd.read_csv(local_dir() / "run" / "eval_epoch_100" / "per_map_metrics.csv")
    u = per_map[per_map.suppressor == "unet_baseline"].merge(
        stored, on=["file_id", "level_index", "line"], suffixes=("", "_stored"))
    check = pd.DataFrame([{
        "maps_compared": len(u), "maps_total": int((per_map.suppressor == "unet_baseline").sum()),
        "max_abs_diff_output_psnr_db": float((u.output_psnr - u.output_psnr_stored).abs().max()),
        "max_abs_diff_output_ssim": float((u.output_ssim - u.output_ssim_stored).abs().max()),
        "max_abs_diff_input_psnr_db": float((u.input_psnr - u.input_psnr_stored).abs().max()),
        "note": "CPU FP32 channels_last inference against the stored GPU FP32 evaluation"}])
    met = []
    for (sir, sup), g in per_map.groupby(["sir_db", "suppressor"]):
        for scope, h in [("both test scenes", g)] + [(f"scene {s}", hh) for s, hh in g.groupby("scene")]:
            before, after, cp = h.res_before.sum(), h.res_after.sum(), h.clean_power.sum()
            met.append({"sir_db": sir, "suppressor": sup, "scope": scope, "n_maps": len(h),
                        "input_psnr_mean": h.input_psnr.mean(), "input_psnr_std": h.input_psnr.std(ddof=0),
                        "output_psnr_mean": h.output_psnr.mean(), "output_psnr_std": h.output_psnr.std(ddof=0),
                        "input_ssim_mean": h.input_ssim.mean(), "output_ssim_mean": h.output_ssim.mean(),
                        "psnr_gain_db": h.output_psnr.mean() - h.input_psnr.mean(),
                        "residual_power_before_db": 10 * np.log10(before / cp),
                        "residual_power_after_db": 10 * np.log10(after / cp),
                        "power_reduction_factor_r": after / before,
                        "power_reduction_db": 10 * np.log10(after / before), "note": NOTE})
    met = pd.DataFrame(met)
    na = pd.DataFrame([{"suppressor": "selected", "status": "not applicable",
                        "reason": ("the stronger detector's classifiers need station features (VV, VH and "
                                   "VH-VV z-scores, incidence angle, NDVI) that a single-channel SAR image "
                                   "does not have"), "note": NOTE}])
    out = {"stage7_image_metrics": met, "stage7_image_line_flags": flags.assign(note=NOTE),
           "stage7_image_replication_check": check, "stage7_image_not_applicable": na}
    for name, t in out.items():
        t.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return out


# --------------------------------------------------------------------------
# Part B: bridge (variant M2) over the full Stage 3 grid
# --------------------------------------------------------------------------

def reduction_factors() -> dict:
    """r(SIR) per suppressor from the image results (both test scenes)."""
    m = pd.read_csv(path("results_aggregate") / "stage7_image_metrics.csv")
    m = m[m.scope == "both test scenes"]
    out = {}
    for sup, g in m.groupby("suppressor"):
        g = g.sort_values("sir_db")
        out[sup] = (g.sir_db.to_numpy(float), np.log10(g.power_reduction_factor_r.to_numpy(float)))
    return out


def r_of(sup_tab, sir: float) -> float:
    """log10 r interpolated linearly in SIR, constant beyond the measured levels."""
    x, ly = sup_tab
    return float(10 ** np.interp(sir, x, ly))


def _bridge_task(ev, k, test, fset, include_cd, rtab) -> pd.DataFrame:
    from threadpoolctl import threadpool_limits

    cfg = load_config()
    grid = rfi.injection_grid(verbose=False)
    fams = cfg["v2_study"]["h2_models"][fset]
    cols = features(fset)
    with threadpool_limits(1):
        models = {f: joblib.load(model_path(ev, fset, f, k)) for f in fams}
        cd = (joblib.load(path("models") / "stage2" / f"{ev}_VV_cd_fold{k}.joblib")
              if include_cd else None)
        clean = derive(test, fset)
        X0 = clean[cols].to_numpy(float)
        y, st = clean["sm"].to_numpy(float), clean["station_id"].to_numpy()
        labels = pd.unique(st)
        codes = pd.Series(np.arange(len(labels)), index=labels)[st].to_numpy()
        p0 = {f: predict(m, X0) for f, m in models.items()}
        sev_rank = {q: i + 1 for i, q in enumerate(grid["severity_q"])}
        ext_rank = {round(e, 6): i + 1 for i, e in enumerate(grid["extent"])}
        acc = {}

        def add(lv, n, v, p):
            e = p - y
            S = np.column_stack([np.bincount(codes, weights=c, minlength=len(labels)) for c in
                                 (np.ones_like(e), e, e * e, np.abs(e), y, y * y, p, p * p, y * p)])
            for factor, level in lv.items():
                key = (factor, level, n, v)
                acc[key] = acc.get(key, 0) + S

        def preds(x):
            X1 = x[cols].to_numpy(float)
            same = (X1 == X0).all(axis=1)
            out = {}
            for f, m in models.items():
                p = p0[f].copy()
                if (~same).any():
                    p[~same] = predict(m, X1[~same])
                out[f] = p
            if include_cd:
                out["cd"] = np.asarray(cd.predict(x), float)
            return out

        for q, rho, pc, pol in product(grid["severity_q"], grid["extent"], grid["p_c"],
                                       grid["polarisation"]):
            lv = {"severity": sev_rank[q], "extent": ext_rank[round(rho, 6)]}
            sir = grid["sir"][q]
            for s in range(cfg["n_seeds"]):
                g = rng("test_injection", ev, k, q, rho, pc, pol, s)
                obs = rfi.inject(test, sir, rho, pc, pol, g)
                variants = {"M1": obs}
                for sup, tab in rtab.items():
                    o2 = obs.copy()
                    for p in rfi.POLS:
                        hit = obs[f"inj_{p}"].to_numpy()
                        r = r_of(tab, sir[p])
                        sig = 10 ** (obs[f"{p}_clean"].to_numpy() / 10)
                        new = 10 * np.log10(sig * (1 + r * rho * 10 ** (-sir[p] / 10)))
                        o2[p] = np.where(hit, new, obs[p].to_numpy())
                    variants[f"M2_{sup}"] = o2
                for v, o in variants.items():
                    x = derive(o, fset)
                    pv = preds(x)
                    for n, p in pv.items():
                        add(lv, n, v, p)
    out = []
    for (factor, level, n, v), S in acc.items():
        t = pd.DataFrame(S, columns=SUM_COLS)
        t.insert(0, "station_id", labels)
        out.append(t.assign(evaluation=ev, fold=k, factor=factor, level=level,
                            feature_set="VV" if n == "cd" else fset, model=n, variant=v))
    return pd.concat(out, ignore_index=True)


def run_bridge(fsets=("F2", "F3", "F4"), n_jobs: int | None = None) -> None:
    n_jobs = load_config()["experiment"]["n_jobs"] if n_jobs is None else n_jobs
    rtab = {s: t for s, t in reduction_factors().items() if s in M2_SUPPRESSORS}
    rfi.injection_grid()
    splits = evaluation_splits(load_matchups())
    for fset in fsets:
        t0 = time.time()
        res = Parallel(n_jobs=n_jobs, max_nbytes=None, verbose=5)(
            delayed(_bridge_task)(ev, k, te, fset, fset == "F2", rtab) for ev, k, _, te in splits)
        print(f"{fset}: bridge done in {time.time() - t0:.0f} s", flush=True)
        pd.concat(res, ignore_index=True).to_csv(
            path("processed") / f"stage7_image_bridge_sums_{fset}.csv.gz", index=False,
            compression=GZIP)


def aggregate_bridge() -> dict[str, pd.DataFrame]:
    from scipy import stats as sps

    from .detector_learned import _add_selected_sums, _same_rows_m0
    from .stage7_persistence import v2_family
    from .stats import _counts, _pct, metrics_from_sums, wilcoxon_one_sided

    v2 = load_config()["v2_study"]
    keep = {(fs, m) for fs, ms in v2["h2_models"].items() for m in ms}
    fsets = [f for f in ("F2", "F3", "F4")
             if (path("processed") / f"stage7_image_bridge_sums_{f}.csv.gz").exists()]
    br = pd.concat([pd.read_csv(path("processed") / f"stage7_image_bridge_sums_{f}.csv.gz")
                    for f in fsets], ignore_index=True)
    br = br[br.factor == "severity"]
    det = pd.concat([pd.read_csv(path("processed") / f"stage7_detector_station_sums_{f}.csv.gz")
                     for f in fsets], ignore_index=True)
    det = _add_selected_sums(_same_rows_m0(det))
    det = det[[(f, m) in keep for f, m in zip(det.feature_set, det.model)]]
    # Check: M1 of the bridge runs equals M1 of the Prompt 3 runs (same seeds).
    k = ["evaluation", "fold", "level", "feature_set", "model", "station_id"]
    a = br[br.variant == "M1"].set_index(k)["e2"]
    b = det[(det.variant == "M1") & (det.factor == "severity")].set_index(k)["e2"].reindex(a.index)
    m1_check = float(((a - b).abs() / b.abs()).max())
    print(f"bridge M1 vs Prompt 3 M1, largest relative difference {m1_check:.2e}", flush=True)
    assert m1_check < 1e-9
    m3 = ["M3_zscore_default", "M3_selected", "M3_oracle"]
    sev = pd.concat([br[br.variant != "M1"], det[(det.factor == "severity") & det.variant.isin(["M1"] + m3)],
                     det[det.factor == "clean"]], ignore_index=True)
    grid = rfi.injection_grid(verbose=False)
    reps = load_config()["n_seeds"] * len(grid["p_c"]) * len(grid["polarisation"]) * 25
    m2 = [f"M2_{s}" for s in M2_SUPPRESSORS]
    rows = []
    for (ev, fs, mdl), g in sev.groupby(["evaluation", "feature_set", "model"]):
        labels = np.sort(g.loc[g.variant == "M0", "station_id"].unique())

        def S(v):
            return g[g.variant == v].groupby("station_id")[SUM_COLS].sum().reindex(labels).fillna(0).to_numpy()
        c = _counts(len(labels), "stage7_bridge", ev, fs, mdl)
        T = {v: S(v) for v in ["M1"] + m2 + m3}
        T["M0"] = S("M0") * reps
        rm = {v: (metrics_from_sums(t.sum(0))["rmse"], metrics_from_sums(c @ t)["rmse"]) for v, t in T.items()}
        d, db = rm["M1"][0] - rm["M0"][0], rm["M1"][1] - rm["M0"][1]
        d_sig = bool(_pct(db)[0] > 0)
        for v in m2 + m3:
            gpt, gb = rm["M1"][0] - rm[v][0], rm["M1"][1] - rm[v][1]
            vs = rm["M3_zscore_default"][0] - rm[v][0], rm["M3_zscore_default"][1] - rm[v][1]
            rows.append({"evaluation": ev, "feature_set": fs, "model": mdl, "variant": v,
                         "n_stations": len(labels), "rmse_M0": rm["M0"][0], "rmse_M1": rm["M1"][0],
                         "rmse_variant": rm[v][0], "D": d, "D_ci_low": _pct(db)[0],
                         "D_ci_high": _pct(db)[1], "D_significant": d_sig,
                         "flag": "" if d_sig else "D not significant", "G": gpt,
                         "G_ci_low": _pct(gb)[0], "G_ci_high": _pct(gb)[1],
                         "share_recovered": gpt / d if d > 0 else np.nan,
                         "rmse_M3_zscore_minus_variant": vs[0], "vs_M3_ci_low": _pct(vs[1])[0],
                         "vs_M3_ci_high": _pct(vs[1])[1], "note": NOTE})
    rec = pd.DataFrame(rows)
    # H4 test (declared): per station RMSE(M3 rolling z-score fill) minus RMSE(M2).
    t = v2["h4"]["test"]
    tests = []
    g_ev = sev[sev.evaluation == t["evaluation"]]
    for fs, models in v2["h2_models"].items():
        for mdl in models:
            g = g_ev[(g_ev.feature_set == fs) & (g_ev.model == mdl)]
            p = g.groupby(["station_id", "variant"])[["e2", "n"]].sum()
            r = np.sqrt(p["e2"] / p["n"]).unstack("variant")
            for sup in t["tested_suppressors"]:
                v = f"M2_{sup}"
                diff = (r[t["against"]] - r[v]).dropna()
                w = wilcoxon_one_sided(r.loc[diff.index, t["against"]].to_numpy(),
                                       r.loc[diff.index, v].to_numpy())
                cc = _counts(len(diff), "stage7_h4", fs, mdl, sup)
                lo, hi = _pct((cc @ diff.to_numpy()) / len(diff))
                tests.append({"hypothesis": "H4", "evaluation": t["evaluation"], "feature_set": fs,
                              "model": mdl, "test": f"{v} better than {t['against']}",
                              "n_stations": len(diff), "mean_diff_rmse": float(diff.mean()),
                              "ci_low": lo, "ci_high": hi, "median_diff_rmse": float(diff.median()),
                              "z": w["z"], "r": w["r"], "p": w["p"]})
    tests = pd.DataFrame(tests)
    h2 = pd.read_csv(path("results_aggregate") / "stage7_persistence_h2.csv")
    family = v2_family({"H2": h2, "H4": tests})
    tests = tests.merge(family[family.hypothesis == "H4"][["feature_set", "model", "test", "p_holm"]],
                        on=["feature_set", "model", "test"], how="left")
    # Descriptive rank correlation: PSNR gain against G(M2), USCRN_cv.
    im = pd.read_csv(path("results_aggregate") / "stage7_image_metrics.csv")
    gain = im[im.scope == "both test scenes"].groupby("suppressor")["psnr_gain_db"].mean()
    cor = []
    for (fs, mdl), g in rec[(rec.evaluation == t["evaluation"]) & rec.variant.isin(m2)].groupby(
            ["feature_set", "model"]):
        g = g.assign(suppressor=g.variant.str[3:]).set_index("suppressor")
        common = [s for s in M2_SUPPRESSORS if s in gain.index and s in g.index]
        rho = sps.spearmanr(gain[common], g.loc[common, "G"]).statistic if len(common) >= 3 else np.nan
        cor.append({"evaluation": t["evaluation"], "feature_set": fs, "model": mdl,
                    "n_suppressors": len(common), "suppressors": ", ".join(common),
                    "spearman_rho_psnr_gain_vs_G": rho,
                    "rank_by_psnr_gain": ", ".join(gain[common].sort_values(ascending=False).index),
                    "rank_by_G": ", ".join(g.loc[common, "G"].sort_values(ascending=False).index),
                    "note": "descriptive only; few suppressors"})
    rt = reduction_factors()
    rtab = pd.DataFrame([{"suppressor": s, "sir_db": float(x), "power_reduction_factor_r": float(10 ** ly)}
                         for s, (xs, lys) in rt.items() for x, ly in zip(xs, lys)])
    out = {"stage7_image_bridge_recovery": rec, "stage7_image_h4": tests,
           "stage7_image_rank_correlation": pd.DataFrame(cor), "stage7_image_v2_family": family,
           "stage7_image_reduction_factors": rtab.assign(
               rule="log10 r interpolated linearly in SIR between the measured levels, constant beyond them")}
    for name, tt in out.items():
        tt.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return out
