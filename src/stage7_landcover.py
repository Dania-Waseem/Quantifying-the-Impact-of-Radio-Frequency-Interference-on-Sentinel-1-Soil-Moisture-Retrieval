"""H6 (optional, RQ4): damage and recovery by land cover class, declared in
config ``v2_study.h6_landcover`` before this analysis.

From the Prompt 3 full-grid station sums (no new run): D, G for fill and
discard with the h2 detectors, and the discard gap to M0 on exactly the
overpasses scored, per evaluation, feature set, h2 model and land cover
class (ESA WorldCover code of the station). Station bootstrap within each
class; classes with fewer than ``min_stations`` stations in an evaluation
are descriptive only (point estimates, no interval). No formal test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import rfi
from .config import load_config, path
from .data import load_matchups
from .detector_learned import _add_selected_sums, _same_rows_m0
from .experiment import SUM_COLS


def station_classes() -> pd.DataFrame:
    cfg = load_config()["v2_study"]["h6_landcover"]["classes"]
    code_to = {c: name for name, codes in cfg.items() for c in codes}
    m = load_matchups()
    s = m.groupby("station_id").agg(network=("network", "first"), lc=("lc", "first")).reset_index()
    s["landcover_class"] = s["lc"].map(code_to).fillna("other")
    return s


def run_landcover() -> dict[str, pd.DataFrame]:
    from .stats import _counts, _pct, metrics_from_sums

    v2 = load_config()["v2_study"]
    min_n = v2["h6_landcover"]["min_stations"]
    dnames = v2["h2_detectors"]
    cls = station_classes()
    fsets = [f for f in ("F2", "F3", "F4")
             if (path("processed") / f"stage7_detector_station_sums_{f}.csv.gz").exists()]
    st = pd.concat([pd.read_csv(path("processed") / f"stage7_detector_station_sums_{f}.csv.gz")
                    for f in fsets], ignore_index=True)
    st = _add_selected_sums(_same_rows_m0(st))
    keep = {(fs, m) for fs, ms in v2["h2_models"].items() for m in ms}
    st = st[[(f, m) in keep for f, m in zip(st.feature_set, st.model)]]
    st = st[st.factor.isin(["severity", "clean"])].merge(cls[["station_id", "landcover_class"]],
                                                         on="station_id")
    grid = rfi.injection_grid(verbose=False)
    reps = load_config()["n_seeds"] * len(grid["p_c"]) * len(grid["polarisation"]) * 25
    rows, counts = [], []
    for (ev, fs, mdl, lc), g in st.groupby(["evaluation", "feature_set", "model", "landcover_class"]):
        labels = np.sort(g.loc[g.variant == "M0", "station_id"].unique())
        ns = len(labels)
        descriptive = ns < min_n

        def S(variant):
            x = g[g.variant == variant]
            return x.groupby("station_id")[SUM_COLS].sum().reindex(labels).fillna(0).to_numpy()

        c = None if descriptive else _counts(ns, "stage7_landcover", ev, fs, mdl, lc)

        def rmse(T):
            return (metrics_from_sums(T.sum(0))["rmse"],
                    None if c is None else metrics_from_sums(c @ T)["rmse"])
        r0, r1 = rmse(S("M0") * reps), rmse(S("M1"))
        base = {"evaluation": ev, "feature_set": fs, "model": mdl, "landcover_class": lc,
                "n_stations": ns, "descriptive_only": descriptive,
                "note": f"fewer than {min_n} stations: point estimate only" if descriptive else ""}

        def rec(q, variant, a, b, **extra):
            pt = a[0] - b[0]
            lo, hi = (np.nan, np.nan) if c is None else _pct(a[1] - b[1])
            rows.append({**base, "quantity": q, "variant": variant, "estimate": float(pt),
                         "ci_low": lo, "ci_high": hi, **extra})
        rec("D", "M1", r1, r0)
        d_sig = (not descriptive) and rows[-1]["ci_low"] > 0
        rows[-1]["D_significant"] = d_sig
        rows.append({**base, "quantity": "rmse_M0", "variant": "M0", "estimate": float(r0[0]),
                     "ci_low": np.nan if c is None else _pct(r0[1])[0],
                     "ci_high": np.nan if c is None else _pct(r0[1])[1]})
        flag = "" if d_sig else ("descriptive only" if descriptive else "D not significant")
        for dn in dnames:
            for pre, method in (("M3_", "fill"), ("M3b_", "discard")):
                rec("G", f"{pre}{dn}", r1, rmse(S(f"{pre}{dn}")), detector=dn, method=method,
                    D_significant=d_sig, flag=flag)
            rec("discard_gap_to_M0_same_rows", f"M3b_{dn}", rmse(S(f"M3b_{dn}")),
                rmse(S(f"M0_same_{dn}")), detector=dn, method="discard")
    out = pd.DataFrame(rows)
    n_cls = (cls.groupby(["network", "landcover_class"]).size().rename("n_stations").reset_index()
             .assign(worldcover_codes=lambda d: d.landcover_class.map(
                 {k: ", ".join(map(str, v)) for k, v in v2["h6_landcover"]["classes"].items()})))
    res = {"stage7_landcover_summary": out, "stage7_landcover_stations": n_cls}
    for name, t in res.items():
        t.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return res
