"""Exploratory subgroup analysis (declared in config ``v2_study.subgroups``).

EXPLORATORY: these analyses are not part of the formal hypotheses. Their
tests form their own Holm family. Every output table carries the label.

From the per-row predictions of the 7 Stage 4 row-level scenarios
(``data/processed/stage7_rows_detectors.csv.gz``), joined to covariates
already in the data (NDVI, soil moisture, acquisition month, ERA5-Land
precipitation; no new downloads). For each subgroup level: degradation D,
recovery G of fill with the rolling z-score detector, recovery G of fill
with the selected stronger detector, and the drought-alert flip rate of M1
against M0, with station bootstrap intervals and the number of stations
and overpasses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config, path
from .data import antecedent_precip, load_precip, load_matchups
from .experiment import evaluation_splits
from .stats import _counts, _pct, wilcoxon_one_sided

LABEL = "EXPLORATORY (not part of the formal hypotheses)"


def add_covariates(rows: pd.DataFrame) -> pd.DataFrame:
    """Subgroup labels for every row (definitions in config)."""
    r = rows.copy()
    r["t"] = pd.to_datetime(r["t"], utc=True)
    # NDVI tercile per station (that station's own terciles).
    q = r.groupby("station_id")["ndvi"].transform
    lo, hi = q(lambda s: s.quantile(1 / 3)), q(lambda s: s.quantile(2 / 3))
    r["ndvi_tercile"] = np.where(r["ndvi"] <= lo, "low", np.where(r["ndvi"] <= hi, "mid", "high"))
    # Soil moisture state against the station median.
    med = r.groupby("station_id")["sm"].transform("median")
    r["sm_state"] = np.where(r["sm"] > med, "above median", "below or at median")
    # Season by month terciles.
    m = r["t"].dt.month
    r["season"] = np.where(m <= 4, "Jan-Apr", np.where(m <= 8, "May-Aug", "Sep-Dec"))
    # Rain: 3-day precipitation sum before the acquisition date, threshold per
    # fold from the training stations of that fold (75th percentile).
    ap = antecedent_precip(load_precip(), [3])
    r["date"] = r["t"].dt.date
    r = r.merge(ap[["station_id", "date", "p3"]], on=["station_id", "date"], how="left")
    m_all = load_matchups()
    m_all["date"] = m_all["t"].dt.date
    m_all = m_all.merge(ap[["station_id", "date", "p3"]], on=["station_id", "date"], how="left")
    thr = {}
    for ev, k, tr, _ in evaluation_splits(load_matchups()):
        x = m_all[m_all["station_id"].isin(set(tr["station_id"]))]["p3"].dropna()
        thr[(ev, k)] = float(x.quantile(0.75))
    r["rain_threshold_mm"] = [thr[(e, k)] for e, k in zip(r["evaluation"], r["fold"])]
    # Overpasses without precipitation (stations with no ERA5-Land series)
    # get no rain label and are left out of the rain subgroup only.
    r["rain"] = np.where(r["p3"].isna(), None,
                         np.where(r["p3"] > r["rain_threshold_mm"], "wet (after rain)", "rest"))
    return r


FACTORS = ["ndvi_tercile", "rain", "sm_state", "season"]


def subgroup_metrics(r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D, G (fill, rolling z-score), G (fill, selected detector) and flip rate
    per subgroup level, with station bootstrap; exploratory tests."""
    q = load_config()["v2_study"]["metrics"]["drought_quantile"]
    ref = r[(r.scenario == r.scenario.min()) & (r.seed == r.seed.min())]
    thr = ref.groupby(["evaluation", "station_id"])["sm"].quantile(q)
    r = r.merge(thr.rename("alert_thr").reset_index(), on=["evaluation", "station_id"])
    pcols = [c for c in r.columns if c.count("|") == 2]
    pairs = sorted({tuple(c.split("|")[:2]) for c in pcols})
    h3 = load_config()["v2_study"]["h3"]
    out, station_d = [], []
    obs_alert = (r["sm"] < r["alert_thr"]).to_numpy()
    y = r["sm"].to_numpy(float)
    for (fs, mdl) in pairs:
        need = [f"{fs}|{mdl}|{v}" for v in ("M0", "M1", "M3_zscore_default", "M3_selected")]
        if not all(c in r for c in need):
            continue
        e2 = {v: (r[c].to_numpy(float) - y) ** 2 for v, c in zip(("M0", "M1", "zd", "sel"), need)}
        flip = ((r[need[1]].to_numpy(float) < r["alert_thr"]) !=
                (r[need[0]].to_numpy(float) < r["alert_thr"])).astype(float)
        role = ("not informative for recovery" if mdl in h3["not_informative_for_recovery"]
                else "primary" if mdl in h3["primary_models"].get(fs, []) else "other")
        for (ev, sc), g_idx in r.groupby(["evaluation", "scenario"]).groups.items():
            gi = np.asarray(r.index.get_indexer(g_idx))
            for factor in FACTORS:
                for level in sorted(r.loc[g_idx, factor].dropna().unique()):
                    sel = gi[(r[factor].to_numpy()[gi] == level)]
                    codes, labels = pd.factorize(r["station_id"].to_numpy()[sel])
                    ns = len(labels)
                    cols = [np.ones(len(sel))] + [e2[v][sel] for v in ("M0", "M1", "zd", "sel")] + [flip[sel]]
                    S = np.column_stack([np.bincount(codes, weights=c, minlength=ns) for c in cols])
                    c = _counts(ns, "stage7_sub", ev, sc, fs, mdl, factor, level)

                    def met(T):
                        rm = {v: np.sqrt(T[..., i + 1] / T[..., 0])
                              for i, v in enumerate(("M0", "M1", "zd", "sel"))}
                        return {"D": rm["M1"] - rm["M0"], "G_fill_zscore": rm["M1"] - rm["zd"],
                                "G_fill_selected": rm["M1"] - rm["sel"],
                                "flip_rate_M1": T[..., 5] / T[..., 0]}
                    pt, bt = met(S.sum(0)), met(c @ S)
                    n_ovp = len(sel) // max(r.loc[g_idx, "seed"].nunique(), 1)
                    for qn in pt:
                        lo, hi = _pct(bt[qn][np.isfinite(bt[qn])])
                        out.append({"evaluation": ev, "scenario": sc, "feature_set": fs,
                                    "model": mdl, "model_role": role, "factor": factor,
                                    "level": level, "quantity": qn, "estimate": float(pt[qn]),
                                    "ci_low": lo, "ci_high": hi, "n_stations": ns,
                                    "n_overpasses": n_ovp, "label": LABEL})
                    # Station-level D for the exploratory tests.
                    with np.errstate(all="ignore"):
                        d_st = np.sqrt(S[:, 2] / S[:, 0]) - np.sqrt(S[:, 1] / S[:, 0])
                    station_d += [{"evaluation": ev, "scenario": sc, "feature_set": fs,
                                   "model": mdl, "factor": factor, "level": level,
                                   "station_id": s_, "D": d_} for s_, d_ in zip(labels, d_st)]
    return pd.DataFrame(out), pd.DataFrame(station_d)


def subgroup_tests(station_d: pd.DataFrame) -> pd.DataFrame:
    """Exploratory paired tests between subgroup levels (own Holm family)."""
    from scipy import stats as sps
    from statsmodels.stats.multitest import multipletests

    h3 = load_config()["v2_study"]["h3"]
    prim = {(fs, m) for fs, ms in h3["primary_models"].items() for m in ms}
    comparisons = {"ndvi_tercile": [("high", "low")], "rain": [("wet (after rain)", "rest")],
                   "sm_state": [("above median", "below or at median")],
                   "season": [("May-Aug", "Jan-Apr"), ("Sep-Dec", "Jan-Apr"), ("Sep-Dec", "May-Aug")]}
    d = station_d[(station_d.evaluation == "USCRN_cv") & station_d.scenario.isin([0, 4])]
    rows = []
    for (sc, fs, mdl), g in d.groupby(["scenario", "feature_set", "model"]):
        if (fs, mdl) not in prim:
            continue
        for factor, pairs in comparisons.items():
            w = g[g.factor == factor].pivot_table(index="station_id", columns="level", values="D")
            for a, b in pairs:
                if a not in w or b not in w:
                    continue
                diff = (w[a] - w[b]).dropna()
                if (diff != 0).sum() < 5:
                    continue
                res = sps.wilcoxon(diff, alternative="two-sided", method="approx")
                z = float(sps.norm.isf(res.pvalue / 2)) * np.sign(diff.median())
                rows.append({"evaluation": "USCRN_cv", "scenario": sc, "feature_set": fs,
                             "model": mdl, "factor": factor, "comparison": f"{a} minus {b}",
                             "n_stations": len(diff), "median_diff_D": float(diff.median()),
                             "mean_diff_D": float(diff.mean()), "z": z,
                             "r": abs(z) / np.sqrt((diff != 0).sum()), "p": float(res.pvalue)})
    t = pd.DataFrame(rows)
    t["p_holm_exploratory"] = multipletests(t["p"], method="holm")[1]
    t["label"] = LABEL
    return t


def run_subgroups() -> dict[str, pd.DataFrame]:
    rows = pd.read_csv(path("processed") / "stage7_rows_detectors.csv.gz")
    r = add_covariates(rows)
    metrics, station_d = subgroup_metrics(r)
    tests = subgroup_tests(station_d)
    defs = pd.DataFrame([{"factor": k, "definition": v, "label": LABEL}
                         for k, v in load_config()["v2_study"]["subgroups"].items()])
    out = {"stage7_subgroups_metrics": metrics, "stage7_subgroups_tests": tests,
           "stage7_subgroups_definitions": defs}
    for name, t in out.items():
        t.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return out
