"""Version 2 tables T12 to T16 (CSV in results/aggregate and one markdown file).

Built only from stored stage7_* and v1 result tables; every name comes from
the central label dictionary ``plotstyle.LABELS``. The stage7_* files keep
their machine codes; only these tables use full names.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import plotstyle as ps
from .config import load_config, path

L = ps.L
EV_FULL = {"USCRN_cv": "USCRN, cross-validation", "OZNET_cv": "OzNet, cross-validation",
           "OZNET_transfer": "OzNet, transfer from USCRN"}


def agg(name):
    return pd.read_csv(path("results_aggregate") / f"{name}.csv")


def _m(model):
    return L("selected_model") if model == "selected" else L(model)


def _ci(est, lo, hi, scale=1e3, d=3):
    return f"{est * scale:.{d}f} [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"


def _p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _test_name(h, test):
    if h == "H1":
        return f"Slope of damage over {test} levels > 0"
    if h == "H2":
        mode = "Consecutive block" if test.startswith("block") else "Whole station"
        return f"{mode} damage > random-overpass damage"
    if h == "H3":
        return f"Selected detector recovers more than rolling z-score ({L(test).lower()})"
    sup = "unet_baseline" if "unet" in test else "stft_mask"
    return f"{L('M2')} with {L(sup)} better than {L('M3').lower()} with rolling z-score"


def t12_hypotheses():
    cfg = load_config()["v2_study"]
    hyp = cfg.get("hypotheses") or {}
    rq = {h: v["question"] for h, v in hyp.items()} if hyp else {}
    fam = agg("stage7_image_v2_family")
    est = []
    h1 = agg("stage7_models_h1")
    for _, r in h1.iterrows():
        est.append(("H1", r.evaluation, r.feature_set, r.model, r.factor,
                    r.mean_slope, r.mean_slope_ci_low, r.mean_slope_ci_high,
                    "mean station slope of damage (10^-3 m³/m³ per level)"))
    for name, col, h, unit in [("stage7_persistence_h2", "mean_diff_D", "H2", "mean damage difference"),
                               ("stage7_detector_h3", "mean_diff_G", "H3", "mean recovery difference"),
                               ("stage7_image_h4", "mean_diff_rmse", "H4", "mean RMSE difference")]:
        t = agg(name)
        tcol = "method" if h == "H3" else "test"
        for _, r in t.iterrows():
            est.append((h, r.evaluation, r.feature_set, r.model, r[tcol], r[col], r.ci_low, r.ci_high,
                        f"{unit} (10^-3 m³/m³)"))
    e = pd.DataFrame(est, columns=["hypothesis", "evaluation", "feature_set", "model", "test",
                                   "est", "lo", "hi", "quantity"])
    t = fam.merge(e, on=["hypothesis", "evaluation", "feature_set", "model", "test"], how="left")
    rows = []
    for _, r in t.iterrows():
        rows.append({
            "Hypothesis": r.hypothesis, "Research question": rq.get(r.hypothesis, ""),
            "Evaluation": EV_FULL[r.evaluation], "Feature set": L(r.feature_set),
            "Model": _m(r.model), "Test": _test_name(r.hypothesis, r.test),
            "Estimate [95% station bootstrap interval]": _ci(r.est, r.lo, r.hi),
            "Quantity": r.quantity, "p (one-sided Wilcoxon)": _p(r.p),
            "Holm-adjusted p (116 tests)": _p(r.p_holm),
            "Significant at 0.05 after Holm": "yes" if r.p_holm < 0.05 else "no"})
    full = pd.DataFrame(rows)
    # Summary per hypothesis, plus H5 and H6 as descriptive.
    summ = []
    for h in ["H1", "H2", "H3", "H4"]:
        g = full[full.Hypothesis == h]
        n_sig = (g["Significant at 0.05 after Holm"] == "yes").sum()
        summ.append({"Hypothesis": h, "Research question": rq.get(h, ""),
                     "Status": "formal test (final Holm family of 116 tests)",
                     "Result": f"{n_sig} of {len(g)} tests significant",
                     "Smallest Holm-adjusted p": _p(fam[fam.hypothesis == h].p_holm.min())})
    ev = agg("stage7_events_models")
    f1 = ev[(ev.quantity == "f1_M0") & (ev.scenario == 0)]
    evd = agg("stage7_events_detectors")
    fl = evd[(evd.evaluation == "USCRN_cv") & (evd.quantity == "flip_rate_hit_M1") & (evd.scenario == 4)]
    f1r = f1.groupby("evaluation").estimate.agg(["min", "max"])
    f1txt = "; ".join(f"{EV_FULL[k]} {100 * v['min']:.0f} to {100 * v['max']:.0f}%" for k, v in f1r.iterrows())
    summ.append({"Hypothesis": "H5", "Research question": rq.get("H5", ""),
                 "Status": "descriptive (no formal test)",
                 "Result": (f"Drought alert skill on clean input (harmonic mean of alert precision and recall) across models: {f1txt}. Alerts "
                            f"flipped by RFI on {100 * fl.estimate.min():.1f} to "
                            f"{100 * fl.estimate.max():.1f}% of contaminated overpasses at severity P90 "
                            "(USCRN, cross-validation)"),
                 "Smallest Holm-adjusted p": "not tested"})
    lc = agg("stage7_landcover_summary")
    d = lc[(lc.evaluation == "USCRN_cv") & (lc.quantity == "D") & lc.feature_set.isin(["F2", "F3", "F4"])
           & lc.model.isin(["rf", "xgb", "hgb", "rf_grid"])]
    rng = d.groupby("landcover_class").estimate.agg(["min", "max"])
    NST = d.groupby("landcover_class").n_stations.first()
    LC = {"grass": "grassland", "shrub": "shrubland", "bare": "bare or sparse", "crop": "cropland",
          "other": "other"}
    summ.append({"Hypothesis": "H6", "Research question": rq.get("H6", ""),
                 "Status": "descriptive (no formal test); classes with fewer than 5 stations descriptive only",
                 "Result": "USCRN, tree models on the three radar feature sets: " + "; ".join(f"{LC[c]} ({NST[c]} stations): damage {1e3 * rng.loc[c, 'min']:.2f} to {1e3 * rng.loc[c, 'max']:.2f}"
                                     f" (10^-3 m³/m³)" for c in ["grass", "shrub", "bare", "crop", "other"]),
                 "Smallest Holm-adjusted p": "not tested"})
    return pd.DataFrame(summ), full


def t13_image():
    m = agg("stage7_image_metrics")
    m = m[m.scope == "both test scenes"]
    rows = []
    for _, r in m.sort_values(["sir_db", "suppressor"], ascending=[False, True]).iterrows():
        rows.append({"Signal-to-interference ratio (dB)": f"{r.sir_db:.0f}", "Suppressor": L(r.suppressor),
                     "Maps": int(r.n_maps),
                     "PSNR before (dB)": f"{r.input_psnr_mean:.2f}", "PSNR after (dB)": f"{r.output_psnr_mean:.2f}",
                     "SSIM before": f"{r.input_ssim_mean:.3f}", "SSIM after": f"{r.output_ssim_mean:.3f}",
                     "Leftover RFI power before (dB)": f"{r.residual_power_before_db:.1f}",
                     "Leftover RFI power after (dB)": f"{r.residual_power_after_db:.1f}",
                     "Power remaining factor": f"{r.power_reduction_factor_r:.5f}"})
    return pd.DataFrame(rows)


def t14_models():
    o = agg("stage7_models_outer")
    rows = []
    for (ev, fs, m), g in o.groupby(["evaluation", "feature_set", "model"], sort=False):
        g = g.set_index("quantity")
        d = g.loc["D"]
        rows.append({"Evaluation": EV_FULL[ev], "Feature set": L(fs), "Model": _m(m),
                     "Outer RMSE, clean input (m³/m³)": f"{g.loc['rmse_M0'].estimate:.4f}",
                     "Outer RMSE, RFI (m³/m³)": f"{g.loc['rmse_M1'].estimate:.4f}",
                     "Damage [95% interval] (10^-3 m³/m³)": _ci(d.estimate, d.ci_low, d.ci_high),
                     "Damage significant": "yes" if d.ci_low > 0 else "no",
                     "Inner-selected in folds (share)": f"{g.loc['rmse_M0'].selected_share:.1f}"
                     if m != "selected" else "per-fold choice"})
    return pd.DataFrame(rows)


def t14_detectors():
    d = agg("stage7_detector_detection")
    piv = d.pivot_table(index=["evaluation", "detector", "severity_level"], columns="quantity",
                        values="estimate").reset_index()
    ch = agg("stage7_detector_chosen")
    chosen = ch.groupby("evaluation").selected_detector.apply(
        lambda s: ", ".join(f"{L(k)} in {v} fold{'s' if v > 1 else ''}" for k, v in s.value_counts().items()))
    rows = []
    for _, r in piv.iterrows():
        rows.append({"Evaluation": EV_FULL[r.evaluation], "Detector": L(r.detector),
                     "Severity level": f"P{[10, 25, 50, 75, 90][int(r.severity_level) - 1]}",
                     "Precision": f"{r.precision:.3f}", "Recall": f"{r.recall:.3f}",
                     "False alarm rate": f"{r.false_alarm_rate:.3f}", "Harmonic mean of precision and recall": f"{r.f1:.3f}",
                     "Inner selection": chosen.get(r.evaluation, "") if r.detector == "selected" else ""})
    return pd.DataFrame(rows)


def t14_recovery():
    r = agg("stage7_detector_recovery")
    rows = []
    for _, x in r.iterrows():
        rows.append({"Evaluation": EV_FULL[x.evaluation], "Feature set": L(x.feature_set),
                     "Model": _m(x.model), "Role": "primary" if x.model_role == "primary"
                     else "not informative for recovery",
                     "Method": L(x.method), "Detector": L(x.detector),
                     "Damage (10^-3 m³/m³)": f"{1e3 * x.D:.3f}",
                     "Damage significant": "yes" if x.D_significant else "no",
                     "Recovery [95% interval] (10^-3 m³/m³)": _ci(x.G, x.G_ci_low, x.G_ci_high),
                     "Share of damage recovered": f"{x.share_recovered:.2f}" if x.D_significant
                     else "not interpretable (damage not significant)"})
    return pd.DataFrame(rows)


def t15_pilot():
    t = agg("T08_hypotheses")
    t = t[t.test.isin(["H3", "H5", "H6_ndvi", "H6_pol"])]
    names = {"H3": "Old H3: mediation (indirect effect of mitigation via backscatter error)",
             "H5": "Old H5: RFI-aware training adds recovery to detect and fill",
             "H6_ndvi": "Old H6: moderation by vegetation (NDVI upper tercile)",
             "H6_pol": "Old H6: moderation by polarisation (VH contaminated)"}
    rows = []
    for _, r in t.iterrows():
        rows.append({"Pilot hypothesis": names[r.test], "Feature set": L(r.feature_set),
                     "Stations": int(r.n),
                     "Median difference or estimate": f"{r.median_diff:.5f}" if pd.notna(r.median_diff)
                     else f"{r.estimate:.5f}",
                     "p": _p(r.p), "Holm-adjusted p (pilot family)": _p(r.p_holm),
                     "Pilot verdict (unchanged)": r.verdict})
    return pd.DataFrame(rows)


def t16_posthoc():
    return pd.DataFrame([
        {"Analysis": "Discard on the same overpasses (clean error on exactly the overpasses each "
                     "detector kept)", "When added": "after seeing the H3 results",
         "Label": "added after seeing results, sensitivity analysis",
         "Result file": "stage7_detector_discard_same_rows.csv", "In the Holm family": "no"},
        {"Analysis": "Subgroups by soil moisture state, recent rain, NDVI tercile and season",
         "When added": "after seeing the H1 results", "Label": "exploratory (not part of the formal hypotheses)",
         "Result file": "stage7_subgroups_metrics.csv, stage7_subgroups_tests.csv", "In the Holm family": "no"},
        {"Analysis": "Stress test beyond the observed severity and extent (P90 to P100)",
         "When added": "declared before the run, as a sensitivity analysis", "Label": "sensitivity analysis",
         "Result file": "stage7_stress_summary.csv, stage7_stress_breakpoints.csv", "In the Holm family": "no"},
        {"Analysis": "Within-station correlation of clean predictions (ridge regression diagnostic figure)",
         "When added": "while making the figures", "Label": "descriptive, derived from stored per-row predictions",
         "Result file": "figure only (no new result file)", "In the Holm family": "no"},
        {"Analysis": "Drought alert transitions from clean to contaminated predictions",
         "When added": "while making the figures", "Label": "descriptive, derived from stored per-row predictions",
         "Result file": "figure only (no new result file)", "In the Holm family": "no"},
        {"Analysis": "Share of overpasses kept after discard",
         "When added": "while making the figures", "Label": "descriptive, derived from stored station sums",
         "Result file": "figure only (no new result file)", "In the Holm family": "no"},
    ])


def _md(df, max_rows=None):
    d = df if max_rows is None else df.head(max_rows)
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines)


def make_tables():
    summ, full = t12_hypotheses()
    tabs = {"T12_v2_hypotheses_summary": summ, "T12_v2_hypotheses_tests": full,
            "T13_image_comparison": t13_image(), "T14a_models": t14_models(),
            "T14b_detectors": t14_detectors(), "T14c_recovery": t14_recovery(),
            "T15_pilot_outcomes": t15_pilot(), "T16_added_analyses": t16_posthoc()}
    for k, t in tabs.items():
        t.to_csv(path("results_aggregate") / f"{k}.csv", index=False)
    intro = ("Networks: US Climate Reference Network (USCRN, 76 stations) and the OzNet soil moisture "
             "network in Australia (OzNet, 12 stations). Intervals are 95% station bootstrap intervals "
             "(5000 resamples). Damage is the increase in RMSE caused by RFI; recovery is the reduction "
             "in RMSE by a mitigation, both in 10^-3 m³/m³ where stated.")
    parts = ["# Version 2 tables (T12 to T16)", "", intro, ""]
    titles = {"T12_v2_hypotheses_summary": "T12a. Hypothesis results (research questions as declared)",
              "T12_v2_hypotheses_tests": "T12b. Every test in the final Holm family (116 tests)",
              "T13_image_comparison": "T13. Image-domain comparison on RFI-Patch (both test scenes). "
                                      "RFI-Patch holds one copied interference pattern; the U-Net run is "
                                      "an implementation replication of the baseline, not a reproduction.",
              "T14a_models": "T14a (appendix). All soil moisture models, outer evaluation",
              "T14b_detectors": "T14b (appendix). All detectors, detection quality by severity",
              "T14c_recovery": "T14c (appendix). Recovery for every model, detector and method "
                               "(damage significance flags kept)",
              "T15_pilot_outcomes": "T15. Pilot outcomes of the old H3, H5 and H6 (unchanged)",
              "T16_added_analyses": "T16. Analyses added after seeing results, and their labels"}
    for k, t in tabs.items():
        parts += [f"## {titles[k]}", "", f"CSV: `results/aggregate/{k}.csv`", "", _md(t), ""]
    (path("results_aggregate") / "T12_T16_tables.md").write_text("\n".join(parts), encoding="utf-8")
    return tabs
