"""H2 (persistence), declared in config ``v2_study.h2`` before any run.

Random, block and station contamination at fraction 0.25 and 0.5, severity
P50 and P90, extent P50 and P90, both polarisations, 10 seeds, all splits.
Random mode uses the Stage 3 seed streams (``test_injection``), so its runs
are the Prompt 3 runs of the same settings; block and station use the
follow-up seed streams (``followup_persistent``). Models: ``h2_models``;
detectors: ``h2_detectors`` (rolling z-score, the inner-selected stronger
detector of each fold, oracle), with fill (M3) and discard (M3b).

For discard, M0 is summed over exactly the overpasses that received a
discard prediction (variant ``M0_same_<detector>``). Drought-alert flips
(prediction below the station's 30th percentile of observed soil moisture,
variant against M0) are counted per station on RFI-hit overpasses and on all
overpasses with a prediction.

Raw per-station sums stay local (``data/processed``); aggregated tables go
to ``results/aggregate/stage7_persistence_*.csv``.
"""

from __future__ import annotations

import time
from itertools import product

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import rfi
from .config import load_config, path, rng
from .data import load_matchups
from .detector_learned import (POLS, _choice, cols_for, dcfg, detector_features, fill_safe,
                               proba)
from .experiment import GZIP, SUM_COLS, evaluation_splits
from .fastops import derive_fast as derive
from .followup import contamination_mask, inject_mask
from .stage7_models import features, model_path, predict

FLIP_COLS = ["n_hit", "flip_hit", "n_all", "flip_all"]


def h2_cfg() -> dict:
    return load_config()["v2_study"]


def scenarios() -> pd.DataFrame:
    """The 24 H2 scenarios (3 modes x 2 fractions x 2 severities x 2 extents)."""
    p = load_config()["followup"]["persistent"]
    grid = rfi.injection_grid(verbose=False)
    rows = []
    for mode, frac, q, e in product(h2_cfg()["h2"]["modes"], p["fraction"], p["severity_q"],
                                    p["extent_q"]):
        rho = rfi.extent_value(grid, e)
        rows.append({"mode": mode, "fraction": frac, "severity_q": q, "extent_q": e,
                     "extent": rho, "sir_VV": grid["sir"][q]["VV"], "sir_VH": grid["sir"][q]["VH"],
                     "polarisation": p["polarisation"],
                     "setting": f"fraction {frac}, P{q} severity, P{e} extent"})
    t = pd.DataFrame(rows)
    t.insert(0, "scenario", range(len(t)))
    return t


def _observe(test, ev, k, sc, s) -> pd.DataFrame:
    """Injected series for one scenario and seed (seed streams as declared)."""
    sir = {"VV": sc.sir_VV, "VH": sc.sir_VH}
    if sc.mode == "random":
        g = rng("test_injection", ev, k, sc.severity_q, sc.extent, sc.fraction, sc.polarisation, s)
        return rfi.inject(test, sir, sc.extent, sc.fraction, sc.polarisation, g)
    g = rng("followup_persistent", ev, k, sc.mode, sc.fraction, sc.severity_q, sc.extent_q, s)
    return inject_mask(test, sir, sc.extent, contamination_mask(test, sc.mode, sc.fraction, g),
                       sc.polarisation)


def h2_flags(obs: pd.DataFrame, choice: dict, sel_det: str, dets: dict) -> dict:
    """Flags of the h2 detectors (identical to detector_learned._flags)."""
    zd = dcfg()["zscore_default"]
    out = {"zscore_default": rfi.detect(obs, tau=zd["tau"], w=zd["window"])}
    if sel_det == "zscore_grid":
        out["selected"] = rfi.detect(obs, tau=choice["zscore_grid"][1], w=choice["zscore_grid"][0])
    else:
        Xc = detector_features(obs)[cols_for(sel_det)].to_numpy(float)
        out["selected"] = pd.DataFrame({f"flag_{p}": proba(dets[(sel_det, p)], Xc) >= choice[sel_det]
                                        for p in POLS}, index=obs.index)
    out["oracle"] = pd.DataFrame({f"flag_{p}": obs[f"inj_{p}"].to_numpy(bool) for p in POLS},
                                 index=obs.index)
    return out


def _task(ev: str, k: int, test: pd.DataFrame, fset: str, include_cd: bool,
          scen: pd.DataFrame) -> pd.DataFrame:
    from threadpoolctl import threadpool_limits

    cfg = load_config()
    v2 = h2_cfg()
    fams = v2["h2_models"][fset]
    dnames = v2["h2_detectors"]
    q_alert = v2["metrics"]["drought_quantile"]
    sel = pd.read_csv(path("processed") / "stage7_detector_selection.csv")
    choice, sel_det = _choice(sel, ev, k)
    cols = features(fset)
    with threadpool_limits(1):
        dets = ({(sel_det, p): joblib.load(path("models") / "stage7_detectors" /
                                           f"{ev}_fold{k}_{sel_det}_{p}.joblib") for p in POLS}
                if sel_det != "zscore_grid" else {})
        models = {f: joblib.load(model_path(ev, fset, f, k)) for f in fams}
        cd = (joblib.load(path("models") / "stage2" / f"{ev}_VV_cd_fold{k}.joblib")
              if include_cd else None)
        clean = derive(test, fset)
        X0 = clean[cols].to_numpy(float)
        y = clean["sm"].to_numpy(float)
        st = clean["station_id"].to_numpy()
        labels = pd.unique(st)
        codes = pd.Series(np.arange(len(labels)), index=labels)[st].to_numpy()
        pos = pd.Series(np.arange(len(clean)), index=clean.index)
        thr = pd.Series(y).groupby(st).transform(lambda s: s.quantile(q_alert)).to_numpy()
        p0 = {f: predict(m, X0) for f, m in models.items()}
        if include_cd:
            p0["cd"] = np.asarray(cd.predict(clean), float)
        names = list(p0)
        a0 = {n: p0[n] < thr for n in names}

        def pred_inputs(inputs: dict) -> dict:
            """Predictions per input and model, aligned to the clean rows (NaN
            where a row is absent or its features are undefined)."""
            meta, blocks, off = {}, [], 0
            for name, x in inputs.items():
                ipos = pos[x.index].to_numpy()
                X1 = x[cols].to_numpy(float)
                same = (X1 == X0[ipos]).all(axis=1)
                valid = np.isfinite(X1).all(axis=1)
                todo = np.flatnonzero(~same & valid)
                meta[name] = (ipos, valid, todo, off)
                blocks.append(X1[todo])
                off += len(todo)
            Xall = np.vstack(blocks) if off else np.empty((0, len(cols)))
            pall = {f: (predict(m, Xall) if off else np.empty(0)) for f, m in models.items()}
            out = {}
            for name, (ipos, valid, todo, o) in meta.items():
                res = {}
                for f in models:
                    p = p0[f][ipos].copy()
                    p[todo] = pall[f][o:o + len(todo)]
                    p[~valid] = np.nan
                    full = np.full(len(clean), np.nan)
                    full[ipos] = p
                    res[f] = full
                if include_cd:
                    full = np.full(len(clean), np.nan)
                    full[ipos] = np.asarray(cd.predict(inputs[name]), float)
                    res["cd"] = full
                out[name] = res
            return out

        acc = {}

        def add(sc_id, n, variant, p, hit, ref=None):
            ok = np.isfinite(p)
            c, yy, pp = codes[ok], y[ok], p[ok]
            e = pp - yy
            cols_ = [np.ones_like(e), e, e * e, np.abs(e), yy, yy * yy, pp, pp * pp, yy * pp]
            flip = ((p < thr) != a0[n]) & ok
            cols_ += [(hit & ok)[ok].astype(float), (flip & hit)[ok].astype(float),
                      np.ones_like(e), flip[ok].astype(float)]
            S = np.column_stack([np.bincount(c, weights=v, minlength=len(labels)) for v in cols_])
            key = (sc_id, n, variant)
            acc[key] = acc.get(key, 0) + S

        for sc in scen.itertuples():
            for s in range(cfg["followup"]["n_seeds"]):
                obs = _observe(test, ev, k, sc, s)
                hit = (obs["inj_VV"] | obs["inj_VH"]).to_numpy()
                fl = h2_flags(obs, choice, sel_det, dets)
                inputs = {"M1": derive(obs, fset)}
                for dn in dnames:
                    inputs[f"M3_{dn}"] = derive(fill_safe(obs, fl[dn])[0], fset)
                    inputs[f"M3b_{dn}"] = derive(rfi.discard(obs, fl[dn]), fset)
                preds = pred_inputs(inputs)
                for n in names:
                    add(sc.scenario, n, "M0", p0[n], hit)
                    for v, pv in preds.items():
                        add(sc.scenario, n, v, pv[n], hit)
                    for dn in dnames:
                        same = np.where(np.isfinite(preds[f"M3b_{dn}"][n]), p0[n], np.nan)
                        add(sc.scenario, n, f"M0_same_{dn}", same, hit)
    out = []
    for (sc_id, n, v), S in acc.items():
        t = pd.DataFrame(S, columns=SUM_COLS + FLIP_COLS)
        t.insert(0, "station_id", labels)
        out.append(t.assign(evaluation=ev, fold=k, scenario=sc_id,
                            feature_set="VV" if n == "cd" else fset, model=n, variant=v,
                            selected_detector=sel_det))
    return pd.concat(out, ignore_index=True)


def run_persistence(n_jobs: int | None = None) -> None:
    """Writes data/processed/stage7_persistence_station_sums.csv.gz (local)."""
    n_jobs = load_config()["experiment"]["n_jobs"] if n_jobs is None else n_jobs
    rfi.injection_grid()
    scen = scenarios()
    splits = evaluation_splits(load_matchups())
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, max_nbytes=None, verbose=5)(
        delayed(_task)(ev, k, te, fset, fset == "F2", scen)
        for fset in ("F4", "F3", "F2") for ev, k, _, te in splits)
    print(f"persistence runs done in {time.time() - t0:.0f} s", flush=True)
    pd.concat(res, ignore_index=True).to_csv(
        path("processed") / "stage7_persistence_station_sums.csv.gz", index=False, compression=GZIP)


# --------------------------------------------------------------------------
# Aggregation, H2 test and the v2 Holm family
# --------------------------------------------------------------------------

def _role(fs: str, model: str) -> str:
    return "h2 model" if model in h2_cfg()["h2_models"].get(fs, []) else "other"


def aggregate_persistence() -> dict[str, pd.DataFrame]:
    from .stats import _counts, _pct, metrics_from_sums

    sums = pd.read_csv(path("processed") / "stage7_persistence_station_sums.csv.gz")
    scen = scenarios()
    sums = sums.merge(scen[["scenario", "mode", "setting"]], on="scenario")
    dnames = h2_cfg()["h2_detectors"]
    rows = []
    for (ev, fs, mdl), g in sums.groupby(["evaluation", "feature_set", "model"]):
        labels = np.sort(g["station_id"].unique())
        scopes = [(m, "all 8 settings", None) for m in h2_cfg()["h2"]["modes"]] + \
                 [(m, s_, s_) for m in h2_cfg()["h2"]["modes"] for s_ in sorted(scen.setting.unique())]
        for mode, scope, setting in scopes:
            x = g[g["mode"] == mode]
            if setting is not None:
                x = x[x.setting == setting]
            T = {v: gg.groupby("station_id")[SUM_COLS + FLIP_COLS].sum().reindex(labels).fillna(0).to_numpy()
                 for v, gg in x.groupby("variant")}
            c = _counts(len(labels), "stage7_h2", ev, fs, mdl, mode, scope)
            rm = {v: (metrics_from_sums(a[:, :9].sum(0))["rmse"], metrics_from_sums(c @ a[:, :9])["rmse"])
                  for v, a in T.items()}
            base = {"evaluation": ev, "feature_set": fs, "model": mdl, "model_role": _role(fs, mdl),
                    "mode": mode, "scope": scope, "n_stations": len(labels)}

            def rec(quantity, variant, pt, b, **extra):
                lo, hi = _pct(np.asarray(b, float))
                rows.append({**base, "quantity": quantity, "variant": variant, "estimate": float(pt),
                             "ci_low": lo, "ci_high": hi, **extra})
            d_pt, d_b = rm["M1"][0] - rm["M0"][0], rm["M1"][1] - rm["M0"][1]
            d_sig = bool(_pct(d_b)[0] > 0)
            rec("rmse_M0", "M0", rm["M0"][0], rm["M0"][1])
            rec("D", "M1", d_pt, d_b, D_significant=d_sig)
            flag = "" if d_sig else "D not significant"
            for dn in dnames:
                for v in (f"M3_{dn}", f"M3b_{dn}"):
                    rec("G", v, rm["M1"][0] - rm[v][0], rm["M1"][1] - rm[v][1], D_significant=d_sig,
                        flag=flag, detector=dn, method="fill" if v.startswith("M3_") else "discard")
                v, s0 = f"M3b_{dn}", f"M0_same_{dn}"
                rec("discard_gap_to_M0_same_rows", v, rm[v][0] - rm[s0][0], rm[v][1] - rm[s0][1],
                    detector=dn, method="discard",
                    share_scored=float(T[v][:, 0].sum() / T["M0"][:, 0].sum()))
            for v, a in T.items():
                if v == "M0" or v.startswith("M0_same_"):
                    continue
                for kind, num, den in (("flip_rate_hit", 10, 9), ("flip_rate_all", 12, 11)):
                    with np.errstate(all="ignore"):
                        pt = a[:, num].sum() / a[:, den].sum()
                        b = (c @ a[:, num]) / (c @ a[:, den])
                    rec(kind, v, pt, b, n_overpass_runs=float(a[:, den].sum()))
    summary = pd.DataFrame(rows)
    tests = h2_test(sums)
    family = v2_family({"H2": tests})
    tests = tests.merge(family[family.hypothesis == "H2"][["feature_set", "model", "test", "p_holm"]],
                        on=["feature_set", "model", "test"], how="left")
    scen_out = scen.assign(seed_streams=np.where(scen["mode"] == "random",
                                                 "test_injection (Stage 3)",
                                                 "followup_persistent (v1 follow-up)"))
    out = {"stage7_persistence_scenarios": scen_out, "stage7_persistence_summary": summary,
           "stage7_persistence_h2": tests, "stage7_persistence_v2_family": family}
    for name, t in out.items():
        t.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return out


def h2_test(sums: pd.DataFrame) -> pd.DataFrame:
    """Per station D pooled over the 8 settings and seeds; persistent minus random."""
    from .stats import _counts, _pct, wilcoxon_one_sided

    v2 = h2_cfg()
    ev = v2["h2"]["test"]["evaluation"]
    rows = []
    g_ev = sums[(sums.evaluation == ev) & sums.variant.isin(["M0", "M1"])]
    for fs, models in v2["h2_models"].items():
        for mdl in models:
            g = g_ev[(g_ev.feature_set == fs) & (g_ev.model == mdl)]
            p = g.groupby(["mode", "station_id", "variant"])[["e2", "n"]].sum()
            rmse = np.sqrt(p["e2"] / p["n"]).unstack("variant")
            dst = (rmse["M1"] - rmse["M0"]).unstack("mode")
            for mode in v2["h2"]["test"]["compare"]:
                diff = (dst[mode] - dst["random"]).dropna()
                w = wilcoxon_one_sided(dst.loc[diff.index, mode].to_numpy(),
                                       dst.loc[diff.index, "random"].to_numpy())
                c = _counts(len(diff), "stage7_h2_test", fs, mdl, mode)
                lo, hi = _pct((c @ diff.to_numpy()) / len(diff))
                rows.append({"hypothesis": "H2", "evaluation": ev, "feature_set": fs, "model": mdl,
                             "test": f"{mode} minus random", "n_stations": len(diff),
                             "mean_D_persistent": float(dst.loc[diff.index, mode].mean()),
                             "mean_D_random": float(dst.loc[diff.index, "random"].mean()),
                             "mean_diff_D": float(diff.mean()), "ci_low": lo, "ci_high": hi,
                             "median_diff_D": float(diff.median()), "z": w["z"], "r": w["r"],
                             "p": w["p"]})
    return pd.DataFrame(rows)


def v2_family(extra: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """v2 Holm family: H1 (primary), H3 and the given new tests. Earlier
    family files are left unchanged; this returns the recomputed family."""
    from statsmodels.stats.multitest import multipletests

    A = path("results_aggregate")
    h1 = pd.read_csv(A / "stage7_models_h1.csv")
    h1 = h1[h1.primary].assign(hypothesis="H1", test=lambda d: d.factor)
    h3 = pd.read_csv(A / "stage7_detector_h3.csv")
    h3 = h3.assign(test=h3.method)
    cols = ["hypothesis", "evaluation", "feature_set", "model", "test", "p"]
    parts = [h1[cols], h3[cols]] + [t.assign(hypothesis=h)[cols] for h, t in extra.items()]
    fam = pd.concat(parts, ignore_index=True)
    ok = fam["p"].notna()
    fam["p_holm"] = np.nan
    fam.loc[ok, "p_holm"] = multipletests(fam.loc[ok, "p"], method="holm")[1]
    fam["note"] = "v2 Holm family: " + ", ".join(sorted(fam.hypothesis.unique())) + " tests"
    return fam
