"""Stress sensitivity (labelled sensitivity; outside the v2 Holm family),
declared in config ``v2_study.stress_sensitivity`` before any run.

The v1 follow-up stress grid (severity P90, P95, P99, P100 x extent P90,
P95, P99, P100 x p_c 0.25 and 0.5, both polarisations, follow-up seed
streams, 10 seeds, all splits) with M0 and M1 on the h2 models (F2, F3, F4,
change detection). For each model, extent and p_c: the lowest severity level
at which D / RMSE_M0 reaches each threshold, with an interval from the same
breakpoint in every station bootstrap resample.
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
from .experiment import GZIP, SUM_COLS, _station_sums, evaluation_splits
from .fastops import derive_fast as derive
from .followup import stress_levels
from .stage7_models import features, model_path, predict

LABEL = "sensitivity"


def scenarios() -> pd.DataFrame:
    s = load_config()["followup"]["stress"]
    sev, ext = stress_levels()
    rows = []
    for q, e, pc in product(s["severity_pct"], s["extent_pct"], s["p_c"]):
        rows.append({"severity_pct": q, "extent_pct": e, "p_c": pc, "extent": ext[e],
                     "sir_VV": sev[q]["VV"]["sir"], "sir_VH": sev[q]["VH"]["sir"],
                     "polarisation": s["polarisation"]})
    t = pd.DataFrame(rows)
    t.insert(0, "scenario", range(len(t)))
    return t


def _task(ev, k, test, fset, include_cd, scen) -> pd.DataFrame:
    from threadpoolctl import threadpool_limits

    fams = load_config()["v2_study"]["h2_models"][fset]
    cols = features(fset)
    out = []
    with threadpool_limits(1):
        models = {f: joblib.load(model_path(ev, fset, f, k)) for f in fams}
        cd = (joblib.load(path("models") / "stage2" / f"{ev}_VV_cd_fold{k}.joblib")
              if include_cd else None)
        clean = derive(test, fset)
        X0 = clean[cols].to_numpy(float)
        y, st = clean["sm"].to_numpy(float), clean["station_id"].to_numpy()
        p0 = {f: predict(m, X0) for f, m in models.items()}
        if include_cd:
            p0["cd"] = np.asarray(cd.predict(clean), float)

        def keep(n, v, sc, s, p):
            t = _station_sums(st, y, p)
            out.append(t.assign(evaluation=ev, fold=k, scenario=sc, seed=s,
                                feature_set="VV" if n == "cd" else fset, model=n, variant=v))
        for n, p in p0.items():
            keep(n, "M0", -1, -1, p)
        for sc in scen.itertuples():
            sir = {"VV": sc.sir_VV, "VH": sc.sir_VH}
            for s in range(load_config()["followup"]["n_seeds"]):
                g = rng("followup_stress", ev, k, sc.severity_pct, sc.extent_pct, sc.p_c, s)
                obs = rfi.inject(test, sir, sc.extent, sc.p_c, sc.polarisation, g)
                x = derive(obs, fset)
                X1 = x[cols].to_numpy(float)
                same = (X1 == X0).all(axis=1)
                for f, m in models.items():
                    p = p0[f].copy()
                    if (~same).any():
                        p[~same] = predict(m, X1[~same])
                    keep(f, "M1", sc.scenario, s, p)
                if include_cd:
                    keep("cd", "M1", sc.scenario, s, np.asarray(cd.predict(obs), float))
    return pd.concat(out, ignore_index=True)


def run_stress(n_jobs: int | None = None) -> None:
    """Writes data/processed/stage7_stress_station_sums.csv.gz (local)."""
    n_jobs = load_config()["experiment"]["n_jobs"] if n_jobs is None else n_jobs
    scen = scenarios()
    splits = evaluation_splits(load_matchups())
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, max_nbytes=None, verbose=5)(
        delayed(_task)(ev, k, te, fset, fset == "F2", scen)
        for fset in ("F4", "F3", "F2") for ev, k, _, te in splits)
    print(f"stress runs done in {time.time() - t0:.0f} s", flush=True)
    pd.concat(res, ignore_index=True).to_csv(
        path("processed") / "stage7_stress_station_sums.csv.gz", index=False, compression=GZIP)


def aggregate_stress() -> dict[str, pd.DataFrame]:
    from .stats import _counts, _pct, metrics_from_sums

    thr = load_config()["v2_study"]["stress_sensitivity"]["thresholds"]
    n_seeds = load_config()["followup"]["n_seeds"]
    sums = pd.read_csv(path("processed") / "stage7_stress_station_sums.csv.gz")
    scen = scenarios()
    levels = sorted(scen.severity_pct.unique())
    summ, bps = [], []
    for (ev, fs, mdl), g in sums.groupby(["evaluation", "feature_set", "model"]):
        labels = np.sort(g["station_id"].unique())
        c = _counts(len(labels), "stage7_stress", ev, fs, mdl)
        S0 = g[g.variant == "M0"].groupby("station_id")[SUM_COLS].sum().reindex(labels).fillna(0).to_numpy()
        r0 = metrics_from_sums(S0.sum(0))["rmse"], metrics_from_sums(c @ S0)["rmse"]
        m1 = g[g.variant == "M1"].merge(scen, on="scenario")
        for (e, pc), h in m1.groupby(["extent_pct", "p_c"]):
            drel_pt, drel_b = [], []
            for q in levels:
                S1 = h[h.severity_pct == q].groupby("station_id")[SUM_COLS].sum().reindex(labels).fillna(0).to_numpy()
                r1 = metrics_from_sums(S1.sum(0))["rmse"], metrics_from_sums(c @ (S1 / n_seeds))["rmse"]
                # M0 sums are one clean copy; M1 sums pool the seeds (same rows,
                # so the ratio is unchanged by scaling the M1 sums per seed).
                d_pt, d_b = r1[0] - r0[0], r1[1] - r0[1]
                drel_pt.append(d_pt / r0[0])
                drel_b.append(d_b / r0[1])
                lo, hi = _pct(d_b)
                rlo, rhi = _pct(d_b / r0[1])
                summ.append({"evaluation": ev, "feature_set": fs, "model": mdl, "severity_pct": q,
                             "extent_pct": e, "p_c": pc, "n_stations": len(labels),
                             "rmse_M0": r0[0], "rmse_M1": r1[0], "D": d_pt, "D_ci_low": lo,
                             "D_ci_high": hi, "D_rel": d_pt / r0[0], "D_rel_ci_low": rlo,
                             "D_rel_ci_high": rhi, "label": LABEL})
            drel_pt, drel_b = np.array(drel_pt), np.column_stack(drel_b)
            for t in thr:
                hit_pt = np.flatnonzero(drel_pt >= t)
                reached = drel_b >= t
                first = np.where(reached.any(1), reached.argmax(1), len(levels))
                names = [f"P{q}" for q in levels] + ["not reached (above P100)"]
                lo_i, hi_i = (int(np.floor(np.quantile(first, 0.025))),
                              int(np.ceil(np.quantile(first, 0.975))))
                bps.append({"evaluation": ev, "feature_set": fs, "model": mdl, "extent_pct": e,
                            "p_c": pc, "threshold_D_rel": t,
                            "breakpoint": names[hit_pt[0]] if len(hit_pt) else names[-1],
                            "ci_low": names[lo_i], "ci_high": names[hi_i],
                            "share_resamples_reached": float(reached.any(1).mean()),
                            "max_D_rel": float(drel_pt.max()), "n_stations": len(labels),
                            "label": LABEL})
    out = {"stage7_stress_scenarios": scen.assign(label=LABEL),
           "stage7_stress_summary": pd.DataFrame(summ),
           "stage7_stress_breakpoints": pd.DataFrame(bps)}
    for name, t in out.items():
        t.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return out
