"""Version 2 result figures (fig18 and up), PNG only at 300 dpi.

Every figure is drawn from the stored stage7_* result tables in
results/aggregate and, read only, from the local per-row and station-sum
files in data/processed. No experiment is rerun. The one exception is the
illustrative RFI-Patch panel, which runs the stored U-Net checkpoint and the
classical suppressors on a single map in memory (no metric is computed from
it and no array is saved).

Every human-readable name comes from ``plotstyle.LABELS`` (``ps.L``); the
machine codes are used only to select rows. Figures with per-station
locations or one station's time series go to figures/private (not tracked),
as for the v1 station map.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import plotstyle as ps
from .config import load_config, path

L = ps.L
EV = "USCRN_cv"
FSETS = ["F2", "F3", "F4"]
MODELS5 = ["rf", "xgb", "hgb", "rf_grid", "ridge"]
TREES = ["rf", "xgb", "hgb", "rf_grid"]
SEV_Q = [10, 25, 50, 75, 90]
SEV_SCEN = {10: 1, 25: 2, 50: 0, 75: 3, 90: 4}        # row-level scenario per severity
MILLI = 1e3
H2DET = ["zscore_default", "selected", "oracle"]
SUPP = ["unet_baseline", "stft_mask", "zscore_default", "oracle"]
LC_ORDER = ["grass", "shrub", "bare", "crop", "other"]
LC_LABEL = {"grass": "Grassland", "shrub": "Shrubland", "bare": "Bare or sparse",
            "crop": "Cropland", "other": "Other"}


def apply() -> None:
    """Shared style plus mathtext in Arial (for the 10^-3 unit labels)."""
    import matplotlib as mpl
    ps.apply()
    mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "mathtext.default": "regular"})


def agg(name: str) -> pd.DataFrame:
    return pd.read_csv(path("results_aggregate") / f"{name}.csv")


def proc(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(path("processed") / name, **kw)


def private_dir():
    return path("figures") / "private"


def _err(lo, est, hi):
    return np.vstack([np.maximum(est - lo, 0), np.maximum(hi - est, 0)])


def _letters(axes, start=0):
    for i, a in enumerate(np.ravel(axes)):
        ps.panel_label(a, f"({chr(97 + start + i)})")


def _mlab(m):
    return L("selected_model") if m == "selected" else L(m)


def _model_handles(models):
    return [Line2D([], [], color=ps.V2_MODEL[m], marker=ps.V2_MODEL_MARKER[m], label=_mlab(m))
            for m in models]


def _det_handles(dets, ls="-"):
    return [Line2D([], [], color=ps.V2_DETECTOR[d], marker="o", linestyle=ls, label=L(d))
            for d in dets]


def _panel_name(ax, text, inside=False, width=26):
    """Panel name: above the axes at the right, or inside at the top left."""
    import textwrap
    text = "\n".join(textwrap.wrap(text, width))
    if inside:
        ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=7)
    else:
        ax.text(1.0, 1.02, text, transform=ax.transAxes, va="bottom", ha="right", fontsize=7)


def sev_ticks():
    return [f"P{q}" for q in SEV_Q]


def _nogrid_x(ax):
    ax.grid(axis="x", visible=False)


# --------------------------------------------------------------------------
# Data and setup
# --------------------------------------------------------------------------

def fig_station_map(name):
    from .data import load_matchups
    m = load_matchups().groupby("station_id").agg(network=("network", "first"),
                                                  lat=("lat", "first"), lon=("lon", "first"))
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double"), 2.5),
                             gridspec_kw={"width_ratios": [1.75, 1]}, layout="constrained")
    for ax, net, (xl, yl) in zip(axes, ["USCRN", "OZNET"],
                                 [((-127, -66), (24, 51)), ((145.4, 148.0), (-35.75, -34.35))]):
        g = m[m.network == net]
        ax.scatter(g.lon, g.lat, s=9, color=ps.NETWORK_COLOURS[net], edgecolor="white",
                   linewidth=0.3, zorder=3)
        ax.text(0.02, 0.03, f"{L(net)}, {len(g)} stations", transform=ax.transAxes, fontsize=7)
        ax.set(xlim=xl, ylim=yl, xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.set_aspect("equal", adjustable="box")
    _letters(axes)
    return ps.save_png(fig, name, private_dir())


def fig_stations_by_class(name):
    t = agg("stage7_landcover_stations")
    fig, ax = plt.subplots(figsize=(ps.width("single"), 2.0), layout="constrained")
    x = np.arange(len(LC_ORDER))
    for k, net in enumerate(["USCRN", "OZNET"]):
        v = t[t.network == net].set_index("landcover_class").reindex(LC_ORDER)["n_stations"].fillna(0)
        xx = x + (k - 0.5) * 0.38
        ax.bar(xx, v.to_numpy(), width=0.38, color=ps.NETWORK_COLOURS[net],
               label=f"{L(net)} ({int(v.sum())} stations)")
        for xi, vi in zip(xx, v.to_numpy()):
            ax.text(xi, vi + 0.8, f"{int(vi)}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [LC_LABEL[c] for c in LC_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Stations")
    ax.set_ylim(0, 70)
    _nogrid_x(ax)
    ax.legend(loc="upper right")
    return ps.save_png(fig, name)


def fig_rfi_strength(name):
    """Injected backscatter error per severity level, one line per extent level.

    Within one grid setting every contaminated overpass receives the same
    error (one SIR per level and polarisation, one extent), so a box plot
    collapses to a line; the spread shown is across the five extent levels.
    """
    from . import rfi
    g = rfi.injection_grid(verbose=False)
    shades = ["#C6DBEF", "#9ECAE1", "#4292C6", "#2171B5", "#08306B"]
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double") * 0.7, 2.2), sharey=True,
                             layout="constrained")
    x = np.arange(5)
    for ax, pol in zip(axes, ["VV", "VH"]):
        for k, (e, c) in enumerate(zip(g["extent"], shades)):
            y = [float(rfi.eps_db(g["sir"][q][pol], e)) for q in g["severity_q"]]
            ax.plot(x, y, color=c, marker="o", markersize=3, linewidth=0.9,
                    label=f"P{SEV_Q[k]} ({100 * e:.0f}% of pixels)")
        ax.set_xticks(x, [f"P{q}\n{g['sir'][q][pol]:.1f} dB" for q in g["severity_q"]])
        ax.set_xlabel(f"Severity level and signal-to-\ninterference ratio, {pol}")
        _nogrid_x(ax)
    top = max(float(rfi.eps_db(g["sir"][q][p], e)) for q in g["severity_q"]
              for p in ("VV", "VH") for e in g["extent"])
    axes[0].set_ylim(0, top * 1.05)
    axes[0].set_ylabel("Injected backscatter error (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), title="Extent level",
               loc="outside right center", title_fontsize=7)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_station_series(name):
    """One USCRN station, reference setting (P50 severity and extent), seed 0.

    Station choice: among USCRN stations, the one whose share of overpasses
    flagged by the rolling z-score is closest to the network median.
    """
    from .data import load_matchups
    base = ["station_id", "t", "evaluation", "seed", "scenario", "inj_VV", "inj_VH"]
    flagc = ["F3|xgb|M3b_zscore_default", "F3|xgb|M3b_rfc"]
    r = proc("stage7_rows_detectors_F3.csv.gz", usecols=base + flagc)
    r = r[(r.evaluation == EV) & (r.scenario == 0) & (r.seed == 0)]
    rate = r.groupby("station_id")[flagc[0]].apply(lambda s: s.isna().mean())
    st = (rate - rate.median()).abs().idxmin()
    g = r[r.station_id == st].copy()
    e = proc("stage7_rows_models_F3.csv.gz",
             usecols=["station_id", "t", "evaluation", "seed", "scenario", "eps_VV"])
    e = e[(e.evaluation == EV) & (e.scenario == 0) & (e.seed == 0) & (e.station_id == st)]
    g = g.merge(e[["t", "eps_VV"]], on="t", how="left")
    mm = load_matchups()
    mm = mm[mm.station_id == st][["t", "VV"]].assign(t=lambda d: d.t.astype(str))
    g["t"] = g.t.astype(str)
    g = g.merge(mm, on="t", how="left")
    g["time"] = pd.to_datetime(g.t, utc=True)
    g = g.sort_values("time")
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(ps.width("double"), 2.6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.1]}, layout="constrained")
    a0.plot(g.time, g.VV, color=ps.DARK_GREY, linewidth=0.7, label="Clean VV")
    hit = g.inj_VV.to_numpy(bool)
    a0.scatter(g.time[hit], (g.VV + g.eps_VV)[hit], s=6, color=ps.GREEN, zorder=3,
               label="VV with injected RFI")
    a0.set_ylabel("VV backscatter (dB)")
    a0.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    rows = [("Injected (true flags)", (g.inj_VV | g.inj_VH).to_numpy(bool), ps.GREEN),
            (L("zscore_default"), g[flagc[0]].isna().to_numpy(), ps.BLUE),
            (L("selected"), g[flagc[1]].isna().to_numpy(), ps.ORANGE)]
    for k, (lab, f, c) in enumerate(rows):
        a1.vlines(g.time[f], k + 0.1, k + 0.9, color=c, linewidth=0.6)
    a1.set_yticks([0.5, 1.5, 2.5], [x[0] for x in rows])
    a1.set_ylim(0, 3)
    a1.invert_yaxis()
    a1.grid(False)
    a1.set_xlabel("Date")
    _letters([a0, a1])
    out = ps.save_png(fig, name, private_dir())
    return out, {"station_flag_rate": float(rate[st]), "median_flag_rate": float(rate.median()),
                 "n_overpasses": len(g)}


# --------------------------------------------------------------------------
# Dose response (H1)
# --------------------------------------------------------------------------

def _dose(name, table, xcol, xlabel):
    t = agg(table)
    t = t[(t.evaluation == EV) & (t.quantity == "D")]
    xs = sorted(t[xcol].unique())
    panels = FSETS + ["VV"]
    fig, axes = plt.subplots(1, 4, figsize=(ps.width("double"), 2.3), sharey=True,
                             layout="constrained")
    for ax, fs in zip(axes, panels):
        models = ["cd"] if fs == "VV" else MODELS5
        for j, m in enumerate(models):
            g = t[(t.feature_set == fs) & (t.model == m)].set_index(xcol).reindex(xs)
            x = np.arange(len(xs)) + (j - (len(models) - 1) / 2) * 0.07
            y = g.estimate.to_numpy() * MILLI
            ax.errorbar(x, y, yerr=_err(g.ci_low.to_numpy() * MILLI, y, g.ci_high.to_numpy() * MILLI),
                        color=ps.V2_MODEL[m], marker=ps.V2_MODEL_MARKER[m], markersize=3,
                        linewidth=0.9, elinewidth=0.5, capsize=0)
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xticks(range(len(xs)), sev_ticks())
        _panel_name(ax, L(fs), inside=True, width=28)
    axes[0].set_ylabel(L("D_milli"))
    fig.supxlabel(xlabel, fontsize=8)
    fig.legend(handles=_model_handles(MODELS5 + ["cd"]), loc="outside upper center", ncol=6)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_d_severity(name):
    return _dose(name, "stage7_models_by_severity", "severity_q", L("severity"))


def fig_d_extent(name):
    return _dose(name, "stage7_models_by_extent", "extent", L("extent"))


def fig_d_heatmap(name):
    t = agg("stage7_models_by_setting")
    t = t[(t.evaluation == EV) & (t.quantity == "D")]
    cases = [("F3", "rf"), ("F2", "xgb")]
    mats = [t[(t.feature_set == fs) & (t.model == m)].pivot(
        index="severity_q", columns="extent", values="estimate") * MILLI for fs, m in cases]
    vmax = max(np.nanmax(M.to_numpy()) for M in mats)
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double") * 0.8, 2.5), layout="constrained")
    for ax, M, (fs, m) in zip(axes, mats, cases):
        A = M.to_numpy()
        im = ax.imshow(A, cmap="Blues", vmin=0, vmax=vmax, origin="lower", aspect="auto")
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if A[i, j] > 0.55 * vmax else ps.BLACK)
        ax.set_xticks(range(5), sev_ticks())
        ax.set_yticks(range(5), sev_ticks())
        ax.set_xlabel("Extent level (percentile)")
        ax.set_ylabel("Severity level (percentile)")
        ax.grid(False)
        _panel_name(ax, f"{L(m)}, {L(fs).lower()}")
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label(L("D_milli"))
    cb.outline.set_visible(False)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_h1_forest(name):
    h = agg("stage7_models_h1")
    h = h[h.evaluation == EV]
    fam = agg("stage7_image_v2_family")
    fam = fam[fam.hypothesis == "H1"].rename(columns={"test": "factor", "p_holm": "p_final"})
    h = h.merge(fam[["feature_set", "model", "factor", "p_final"]], how="left",
                on=["feature_set", "model", "factor"])
    # Rows: a bold header row per feature set, then its models.
    order = []
    for fs in FSETS + ["VV"]:
        order.append((fs, None))
        order += [(fs, m) for m in (["cd"] if fs == "VV" else MODELS5 + ["selected"])]
    ys = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double"), 5.0), sharey=True,
                             layout="constrained")
    for ax, fac in zip(axes, ["severity", "extent"]):
        g = h[h.factor == fac].set_index(["feature_set", "model"])
        for yi, (fs, m) in zip(ys, order):
            if m is None:
                continue
            row = g.loc[(fs, m)]
            e, l, u = row.mean_slope * MILLI, row.mean_slope_ci_low * MILLI, row.mean_slope_ci_high * MILLI
            s = row.p_final < 0.05
            c = ps.V2_MODEL[m]
            ax.plot([l, u], [yi, yi], color=c, linewidth=0.8)
            ax.plot(e, yi, marker=ps.V2_MODEL_MARKER[m], color=c, markersize=4,
                    markerfacecolor=c if s else "white", markeredgewidth=0.8)
        ax.axvline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xlabel(f"Slope of damage over {fac} levels\n($10^{{-3}}$ m³/m³ per level)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [L(fs) if m is None else _mlab(m) for fs, m in order])
    for lab, (fs, m) in zip(axes[0].get_yticklabels(), order):
        if m is None:
            lab.set_fontweight("bold")
        elif m in ("ridge", "selected"):
            lab.set_color(ps.DARK_GREY)
            lab.set_fontstyle("italic")
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", color=ps.DARK_GREY, linestyle="none",
                      label="Holm-adjusted p < 0.05 (final family)"),
               Line2D([], [], marker="o", color=ps.DARK_GREY, markerfacecolor="white",
                      linestyle="none", label="Not significant or not tested"),
               Line2D([], [], color="none", label="Italic: ridge regression and inner-selected model")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    _letters(axes)
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Persistence (H2)
# --------------------------------------------------------------------------

def fig_h2_modes(name):
    s = agg("stage7_persistence_summary")
    s = s[(s.evaluation == EV) & (s.scope == "all 8 settings") & (s.quantity == "D")
          & (s.variant == "M1")]
    h2m = load_config()["v2_study"]["h2_models"]
    panels = [(fs, h2m[fs]) for fs in FSETS] + [("VV", h2m["VV"])]
    modes = ["random", "block", "station"]
    ticks = ["Random", "Block", "Station"]
    fig, axes = plt.subplots(1, 4, figsize=(ps.width("double"), 2.4), sharey=True,
                             layout="constrained")
    for ax, (fs, models) in zip(axes, panels):
        x = np.arange(len(modes))
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            g = s[(s.feature_set == fs) & (s.model == m)].set_index("mode").reindex(modes)
            y = g.estimate.to_numpy() * MILLI
            xx = x + (k - (len(models) - 1) / 2) * w
            ax.bar(xx, y, width=w, color=ps.V2_MODEL[m])
            ax.errorbar(xx, y, yerr=_err(g.ci_low.to_numpy() * MILLI, y, g.ci_high.to_numpy() * MILLI),
                        fmt="none", ecolor=ps.BLACK, elinewidth=0.5, capsize=0)
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xticks(x, ticks)
        _nogrid_x(ax)
        _panel_name(ax, L(fs), inside=True, width=28)
    axes[0].set_ylabel(L("D_milli"))
    axes[0].set_ylim(None, 4.9)
    fig.legend(handles=[Patch(color=ps.V2_MODEL[m], label=L(m)) for m in TREES + ["cd"]],
               loc="outside upper center", ncol=5)
    _letters(axes)
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------

DET_RULE = ["zscore_default", "zscore_grid", "oracle"]
DET_LEARN = ["logistic", "gbc", "rfc", "selected", "oracle"]


def fig_detection(name):
    d = agg("stage7_detector_detection")
    d = d[d.evaluation == EV]
    qs = [("precision", "Precision"), ("recall", "Recall"), ("false_alarm_rate", "False alarm rate")]
    fig, axes = plt.subplots(2, 3, figsize=(ps.width("double"), 3.9), sharex=True,
                             layout="constrained")
    for r, dets in enumerate([DET_RULE, DET_LEARN]):
        for c, (q, lab) in enumerate(qs):
            ax = axes[r, c]
            for j, det in enumerate(dets):
                g = d[(d.detector == det) & (d.quantity == q)].sort_values("severity_level")
                x = g.severity_level.to_numpy() + (j - (len(dets) - 1) / 2) * 0.05
                ax.errorbar(x, g.estimate, yerr=_err(g.ci_low.to_numpy(), g.estimate.to_numpy(),
                                                     g.ci_high.to_numpy()),
                            color=ps.V2_DETECTOR[det], marker="o", markersize=3, linewidth=0.9,
                            elinewidth=0.5, capsize=0)
            ax.set_ylim(-0.03, 1.03)
            ax.set_ylabel(lab)
            ax.set_xticks(range(1, 6), sev_ticks())
            if r == 1:
                ax.set_xlabel("Severity level (percentile)")
        axes[r, 2].legend(handles=_det_handles(dets), loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _letters(axes)
    return ps.save_png(fig, name)


def _confusion(det, level):
    c = proc("stage7_detector_counts.csv.gz")
    c = c[(c.evaluation == EV) & (c.severity_level == level)]
    c = c[c.detector == c.selected_detector] if det == "selected" else c[c.detector == det]
    t = c[["tp", "fp", "fn", "tn"]].sum()
    M = np.array([[t.tp, t.fn], [t.fp, t.tn]], float)
    return M / M.sum(1, keepdims=True), M


def fig_confusion(name):
    dets = ["zscore_default", "selected", "oracle"]
    fig, axes = plt.subplots(2, 3, figsize=(ps.width("double"), 3.9), layout="constrained")
    for r, level in enumerate([1, 5]):
        for c, det in enumerate(dets):
            ax = axes[r, c]
            P, _ = _confusion(det, level)
            im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{100 * P[i, j]:.1f}%", ha="center", va="center", fontsize=7,
                            color="white" if P[i, j] > 0.55 else ps.BLACK)
            ax.set_xticks([0, 1], ["Flagged", "Not flagged"])
            ax.set_yticks([0, 1], ["RFI", "Clean"])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            _panel_name(ax, f"{L(det)}, severity P{SEV_Q[level - 1]}")
            if c == 0:
                ax.set_ylabel("True state of the overpass")
            if r == 1:
                ax.set_xlabel("Detector decision")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Share of the row (%)")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0", "25", "50", "75", "100"])
    cb.outline.set_visible(False)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_pr_scatter(name):
    d = agg("stage7_detector_detection")
    d = d[d.evaluation == EV].pivot_table(index=["detector", "severity_level"], columns="quantity",
                                          values="estimate").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double"), 2.9), sharey=True,
                             layout="constrained")
    sizes = {1: 6, 2: 12, 3: 20, 4: 30, 5: 42}
    for ax, dets in zip(axes, [DET_RULE, DET_LEARN]):
        for det in dets:
            g = d[d.detector == det].sort_values("severity_level")
            ax.plot(g.recall, g.precision, color=ps.V2_DETECTOR[det], linewidth=0.6)
            ax.scatter(g.recall, g.precision, s=[sizes[k] for k in g.severity_level],
                       color=ps.V2_DETECTOR[det], zorder=3, edgecolor="white", linewidth=0.3)
        ax.set(xlim=(-0.02, 1.04), ylim=(-0.02, 1.04), xlabel="Recall")
    axes[0].set_ylabel("Precision")
    size_h = [Line2D([], [], marker="o", color=ps.DARK_GREY, linestyle="none",
                     markersize=np.sqrt(sizes[k]), label=f"Severity P{SEV_Q[k - 1]}")
              for k in (1, 3, 5)]
    dets = ["zscore_default", "zscore_grid", "logistic", "gbc", "rfc", "selected", "oracle"]
    fig.legend(handles=_det_handles(dets) + [Line2D([], [], color="none", label="")] + size_h,
               loc="outside right center")
    _letters(axes)
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Recovery
# --------------------------------------------------------------------------

def _recovery_table():
    r = agg("stage7_detector_recovery")
    return r[(r.evaluation == EV) & (r.model_role == "primary")]


def fig_recovery(name):
    r = _recovery_table()
    h3 = load_config()["v2_study"]["h3"]["primary_models"]
    fig = plt.figure(figsize=(ps.width("double"), 4.6), layout="constrained")
    mos = fig.subplot_mosaic([["F2", "F3", "F4"], ["VV", "leg", "leg"]],
                             gridspec_kw={"height_ratios": [4, 1.5]})
    mos["F3"].sharey(mos["F2"])
    mos["F4"].sharey(mos["F2"])
    mos["F3"].sharex(mos["F2"])
    mos["F4"].sharex(mos["F2"])
    offs = {(d, m): o for (d, m), o in zip([(d, m) for d in H2DET for m in ("fill", "discard")],
                                           np.linspace(-0.32, 0.32, 6))}
    axes = [mos[k] for k in FSETS + ["VV"]]
    for ax, fs in zip(axes, FSETS + ["VV"]):
        models = h3[fs]
        dflag = r[r.feature_set == fs].groupby("model").D_significant.first()
        for i, mdl in enumerate(models):
            y0 = len(models) - 1 - i
            if not dflag.get(mdl, True):
                ax.axhspan(y0 - 0.45, y0 + 0.45, color=ps.LIGHT, zorder=0, linewidth=0)
            for det in H2DET:
                for meth in ("fill", "discard"):
                    g = r[(r.feature_set == fs) & (r.model == mdl) & (r.detector == det)
                          & (r.method == meth)]
                    if g.empty:
                        continue
                    g = g.iloc[0]
                    y = y0 + offs[(det, meth)]
                    e, lo, hi = g.G * MILLI, g.G_ci_low * MILLI, g.G_ci_high * MILLI
                    c = ps.V2_DETECTOR[det]
                    ax.plot([lo, hi], [y, y], color=c, linewidth=0.7)
                    ax.plot(e, y, marker="o" if meth == "fill" else "s", color=c, markersize=3.5,
                            markerfacecolor=c if meth == "fill" else "white", markeredgewidth=0.8)
        ax.axvline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_yticks(range(len(models))[::-1], [L(m) for m in models])
        ax.set_ylim(-0.5, len(models) - 0.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(L("G_milli"))
        _panel_name(ax, L(fs))
    for k in ("F3", "F4"):
        mos[k].tick_params(axis="y", labelleft=False)
    handles = _det_handles(H2DET, ls="none") + [
        Line2D([], [], marker="o", color=ps.DARK_GREY, linestyle="none", label=L("fill")),
        Line2D([], [], marker="s", color=ps.DARK_GREY, markerfacecolor="white", linestyle="none",
               label=L("discard")),
        Patch(color=ps.LIGHT, label="Grey band: damage not significant")]
    mos["leg"].axis("off")
    mos["leg"].legend(handles=handles, loc="center", ncol=2)
    _letters(axes)
    return ps.save_png(fig, name)


def _share_kept():
    from .detector_learned import _add_selected_sums
    out = []
    for fs in FSETS:
        st = proc(f"stage7_detector_station_sums_{fs}.csv.gz")
        st = st[(st.evaluation == EV) & (st.factor != "clean")]
        st = _add_selected_sums(st)
        n = st.groupby(["model", "variant"]).n.sum()
        for (mdl, v), val in n.items():
            if v.startswith("M3b_"):
                out.append({"feature_set": fs, "model": mdl, "detector": v[4:],
                            "share_kept": val / n[(mdl, "M1")]})
    return pd.DataFrame(out)


def fig_same_rows(name):
    d = agg("stage7_detector_discard_same_rows")
    d = d[(d.evaluation == EV) & (d.scope == "all settings") & (d.model_role == "primary")
          & d.feature_set.isin(FSETS)]
    d = d.merge(_share_kept(), on=["feature_set", "model", "detector"], how="left")
    dets = ["zscore_default", "zscore_grid", "logistic", "gbc", "rfc", "oracle"]
    fig, axes = plt.subplots(1, 3, figsize=(ps.width("double"), 2.6), sharey=True, sharex=True,
                             layout="constrained")
    for ax, fs in zip(axes, FSETS):
        for det in dets:
            g = d[(d.feature_set == fs) & (d.detector == det)]
            for _, row in g.iterrows():
                y = row.gap * MILLI
                ax.errorbar(row.share_kept * 100, y,
                            yerr=_err(np.array([row.gap_ci_low]) * MILLI, np.array([y]),
                                      np.array([row.gap_ci_high]) * MILLI),
                            color=ps.V2_DETECTOR[det], marker=ps.V2_MODEL_MARKER[row.model],
                            markersize=3.5, elinewidth=0.4, capsize=0, linestyle="none")
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xlabel("Overpasses kept after discard (%)")
        _panel_name(ax, L(fs))
    axes[0].set_ylabel("Discard error minus clean error\non the same overpasses ($10^{-3}$ m³/m³)")
    det_h = [Line2D([], [], color=ps.V2_DETECTOR[x], marker="o", linestyle="none", label=L(x))
             for x in dets]
    mod_h = [Line2D([], [], color=ps.DARK_GREY, marker=ps.V2_MODEL_MARKER[m], linestyle="none",
                    label=L(m)) for m in TREES]
    fig.legend(handles=det_h + [Line2D([], [], color="none", label="")] + mod_h,
               loc="outside right center")
    _letters(axes)
    return ps.save_png(fig, name)


def fig_share_recovered(name):
    """Share of damage recovered; values beyond the axis range are written in
    the margin next to an arrow; rows with damage not significant are masked."""
    r = _recovery_table()
    h3 = load_config()["v2_study"]["h3"]["primary_models"]
    order = []
    for fs in FSETS + ["VV"]:
        order.append((fs, None))
        order += [(fs, m) for m in h3[fs]]
    ys = np.arange(len(order))[::-1]
    lo_clip, hi_clip = -4.0, 2.0
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double"), 5.2), sharey=True,
                             layout="constrained")
    for ax, meth in zip(axes, ("fill", "discard")):
        for y0, (fs, mdl) in zip(ys, order):
            if mdl is None:
                continue
            for k, det in enumerate(H2DET):
                g = r[(r.feature_set == fs) & (r.model == mdl) & (r.detector == det)
                      & (r.method == meth)]
                if g.empty:
                    continue
                g = g.iloc[0]
                y = y0 + (1 - k) * 0.28
                c = ps.V2_DETECTOR[det]
                if not g.D_significant:
                    ax.plot(0, y, marker="x", color=ps.MID_GREY, markersize=3.5)
                    continue
                v = g.share_recovered
                vc = min(max(v, lo_clip), hi_clip)
                ax.plot([0, vc], [y, y], color=c, linewidth=0.8)
                if v < lo_clip or v > hi_clip:
                    ax.plot(vc, y, marker="<" if v < lo_clip else ">", color=c, markersize=3.5)
                    ax.text(vc - 0.15 if v < lo_clip else vc + 0.15, y, f"{v:.1f}", fontsize=7,
                            va="center", ha="right" if v < lo_clip else "left", color=c)
                else:
                    ax.plot(vc, y, marker="o", color=c, markersize=3)
        ax.axvline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.axvline(1, color=ps.DARK_GREY, linewidth=0.5, linestyle=":")
        ax.set_xlim(lo_clip - 1.25, hi_clip + 1.1)
        ax.set_xticks(np.arange(lo_clip, hi_clip + 0.5, 1))
        ax.set_xlabel(f"{L('RR')}, {L(meth).lower()}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [L(fs) if m is None else L(m) for fs, m in order])
    for lab, (fs, m) in zip(axes[0].get_yticklabels(), order):
        if m is None:
            lab.set_fontweight("bold")
    axes[0].tick_params(axis="y", length=0)
    handles = _det_handles(H2DET, ls="none") + [
        Line2D([], [], marker="x", color=ps.MID_GREY, linestyle="none",
               label="Masked: damage not significant"),
        Line2D([], [], color=ps.DARK_GREY, linestyle=":", label="Full recovery")]
    fig.legend(handles=handles, loc="outside upper center", ncol=5)
    _letters(axes)
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Image domain and bridge (H4)
# --------------------------------------------------------------------------

SIRS = [0.0, -10.0, -20.0, -30.0]


def _image_metrics():
    m = agg("stage7_image_metrics")
    m = m[m.scope == "both test scenes"].copy()
    m["ssim_gain"] = m.output_ssim_mean - m.input_ssim_mean
    return m


def fig_image_gains(name):
    m = _image_metrics()
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double"), 2.5), layout="constrained")
    x = np.arange(len(SIRS))
    w = 0.2
    for ax, col, lab in zip(axes, ["psnr_gain_db", "ssim_gain"], ["PSNR gain (dB)", "SSIM gain"]):
        for k, sup in enumerate(SUPP):
            g = m[m.suppressor == sup].set_index("sir_db").reindex(SIRS)
            ax.bar(x + (k - 1.5) * w, g[col].to_numpy(), width=w, color=ps.V2_DETECTOR[sup])
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xticks(x, [f"{s:.0f}" for s in SIRS])
        ax.set_xlabel(L("SIR"))
        ax.set_ylabel(lab)
        _nogrid_x(ax)
    fig.legend(handles=[Patch(color=ps.V2_DETECTOR[s], label=L(s)) for s in SUPP],
               loc="outside upper center", ncol=4)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_image_power(name):
    m = _image_metrics()
    fig, axes = plt.subplots(1, 4, figsize=(ps.width("double"), 2.3), sharey=True,
                             layout="constrained")
    for ax, sir in zip(axes, SIRS):
        g = m[m.sir_db == sir].set_index("suppressor").reindex(SUPP)
        y = np.arange(len(SUPP))[::-1]
        before = g.residual_power_before_db.to_numpy()
        after = g.residual_power_after_db.to_numpy()
        for yi, b, a, s in zip(y, before, after, SUPP):
            ax.plot([b, a], [yi, yi], color=ps.V2_DETECTOR[s], linewidth=1.0)
            ax.plot(b, yi, marker="o", color=ps.MID_GREY, markersize=4)
            ax.plot(a, yi, marker="o", color=ps.V2_DETECTOR[s], markersize=4)
        ax.set_yticks(y, [L(s) for s in SUPP])
        ax.set_ylim(-0.6, len(SUPP) - 0.4)
        ax.grid(axis="y", visible=False)
        _panel_name(ax, f"{sir:.0f} dB")
    fig.supxlabel("Leftover RFI power relative to the clean map (dB)", fontsize=8)
    fig.legend(handles=[Line2D([], [], marker="o", color=ps.MID_GREY, linestyle="none",
                               label="Before suppression"),
                        Line2D([], [], marker="o", color=ps.DARK_GREY, linestyle="none",
                               label="After suppression (colour of the suppressor)")],
               loc="outside upper center", ncol=2)
    _letters(axes)
    return ps.save_png(fig, name)


def _example_maps(fid="RFI-1/s3", sir=-20.0):
    """Clean, contaminated and suppressed maps of one line (in memory only)."""
    import json
    import os
    from pathlib import Path
    import torch
    from . import stage7_image as si
    D, P, map_metrics, MapConfig, magnitude_maps = si._baseline_modules()
    from magmap import model as M
    run = si.local_dir() / "run"
    cfg = json.load(open(run / "config_resolved.json"))["config"]
    ck = torch.load(run / "checkpoints" / "epoch_100.pt", map_location="cpu", weights_only=False)
    mcfg = MapConfig.from_dict(ck["map_config"])
    norm = ck["normalization"]
    model = M.build_unet(cfg["model"]["dim"]).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    cwd = Path.cwd()
    os.chdir(si.local_dir() / "code")
    try:
        idx = P.index_dataset(cfg)
        store = D.SliceStore(idx["paths"])
    finally:
        os.chdir(cwd)
    k = next(key for key, v in D.LEVELS.items() if v == sir)
    ss = store.get(fid)
    aff = np.zeros(ss.shape[2], bool)
    aff[D.affected_lines(ss, k)] = True
    lines = np.flatnonzero(aff)
    j = int(lines[len(lines) // 2])
    x, y, sc = D.pair_maps(store, fid, k, j, mcfg, norm)
    with torch.inference_mode():
        u = model(torch.from_numpy(x)[None, None]).float()[0, 0].numpy()
    stft, _ = si.stft_mask(x.astype(np.float64), si.h4_cfg()["stft_mask"]["tau"])
    maps = si.LineMaps(ss[k], mcfg, magnitude_maps)
    kfill = load_config()["fill"]["k"]
    out = {"clean": y, "contaminated": x, "unet_baseline": u, "stft_mask": stft}
    for nm, f in [("zscore_default", si.line_flags_zscore(ss[k])), ("oracle", aff)]:
        filled, _ = si.line_fill(j, f, maps, kfill)
        out[nm] = x if filled is None else filled / sc
    return out


def fig_image_example(name):
    maps = _example_maps()
    order = ["clean", "contaminated", "unet_baseline", "stft_mask", "zscore_default", "oracle"]
    titles = {"clean": "Clean", "contaminated": "Contaminated, -20 dB"}
    db = {k: 20 * np.log10(np.maximum(np.abs(v), 1e-6)) for k, v in maps.items()}
    vmax = np.percentile(db["clean"], 99.5)
    vmin = vmax - 60
    fig, axes = plt.subplots(1, 6, figsize=(ps.width("double"), 1.75), layout="constrained")
    for ax, k in zip(axes, order):
        im = ax.imshow(db[k], cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.5, -0.04, titles[k] if k in titles else L(k), transform=ax.transAxes, ha="center", va="top",
                fontsize=7)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01, aspect=25)
    cb.set_label("Magnitude (dB, relative)", fontsize=7)
    cb.set_ticks([vmin, vmin + 30, vmax], labels=["-60", "-30", "0"])
    cb.outline.set_visible(False)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_psnr_vs_recovery(name):
    m = _image_metrics()
    gain = m.groupby("suppressor").psnr_gain_db.mean()
    b = agg("stage7_image_bridge_recovery")
    b = b[b.evaluation == EV]
    cases = [("F2", "xgb"), ("F3", "xgb"), ("F4", "xgb"), ("VV", "cd")]
    fig, axes = plt.subplots(2, 2, figsize=(ps.width("double") * 0.8, 4.0), sharex=True,
                             sharey=True, layout="constrained")
    axes = axes.ravel()
    # label offsets (dx in dB, dy in share) and alignment per suppressor
    off = {"unet_baseline": (0, -0.16, "center"), "stft_mask": (0, 0.15, "center"),
           "zscore_default": (1.2, -0.16, "left"), "oracle": (1.2, 0.16, "left")}
    for ax, (fs, mdl) in zip(axes, cases):
        for sup in SUPP:
            g = b[(b.feature_set == fs) & (b.model == mdl) & (b.variant == f"M2_{sup}")]
            if g.empty:
                continue
            v = g.share_recovered.iloc[0]
            ax.plot(gain[sup], v, marker="o", color=ps.V2_DETECTOR[sup], markersize=4.5,
                    linestyle="none")
            dx, dy, ha = off[sup]
            ax.text(gain[sup] + dx, v + dy, L(sup), fontsize=7, color=ps.V2_DETECTOR[sup],
                    ha=ha, va="center")
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.axhline(1, color=ps.DARK_GREY, linewidth=0.5, linestyle=":")
        ax.set_xlim(-6, 26)
        ax.set_ylim(-1.0, 1.35)
        _panel_name(ax, f"{L(mdl)}, {L(fs).lower()}" if fs != "VV" else L("VV"), width=50)
    fig.supylabel(f"{L('RR')} ({L('M2').lower()})", fontsize=8)
    fig.supxlabel("Mean PSNR gain over the four signal-to-interference ratios (dB)", fontsize=8)
    _letters(axes)
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Decisions (H5): drought alerts from the per-row predictions
# --------------------------------------------------------------------------

def _alert_rows(fset, cols):
    """Rows of the strongest severity (P90), USCRN, with the station's own
    30th-percentile drought threshold (the same rule as stage7.event_metrics)."""
    src = "stage7_rows_models_F2.csv.gz" if fset == "VV" else f"stage7_rows_models_{fset}.csv.gz"
    r = proc(src, usecols=["station_id", "evaluation", "seed", "scenario", "sm", "inj_VV", "inj_VH"]
             + cols)
    r = r[r.evaluation == EV]
    q = load_config()["v2_study"]["metrics"]["drought_quantile"]
    ref = r[(r.scenario == r.scenario.min()) & (r.seed == r.seed.min())]
    thr = ref.groupby("station_id").sm.quantile(q)
    r = r[r.scenario == SEV_SCEN[90]].copy()
    r["thr"] = r.station_id.map(thr)
    r["obs"] = r.sm < r.thr
    r["hit"] = r.inj_VV | r.inj_VH
    return r


def fig_alert_confusion(name):
    cases = [("F3", "xgb"), ("VV", "cd")]
    fig, axes = plt.subplots(2, 2, figsize=(ps.width("double") * 0.72, 3.6), layout="constrained")
    for r_i, (fs, mdl) in enumerate(cases):
        c0, c1 = f"{fs}|{mdl}|M0", f"{fs}|{mdl}|M1"
        r = _alert_rows(fs, [c0, c1])
        r = r[r.hit]
        for c_i, (col, v) in enumerate([(c0, "M0"), (c1, "M1")]):
            a = r[col] < r.thr
            M = np.array([[(a & r.obs).sum(), (~a & r.obs).sum()],
                          [(a & ~r.obs).sum(), (~a & ~r.obs).sum()]], float)
            P = M / M.sum(1, keepdims=True)
            ax = axes[r_i, c_i]
            im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{100 * P[i, j]:.1f}%", ha="center", va="center", fontsize=7,
                            color="white" if P[i, j] > 0.55 else ps.BLACK)
            ax.set_xticks([0, 1], ["Alert", "No alert"])
            ax.set_yticks([0, 1], ["Drought", "No drought"])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            _panel_name(ax, L(v), width=50)
            if c_i == 0:
                ax.set_ylabel(f"{L(mdl)}" + ("" if fs == "VV" else f", {L(fs).lower()}")
                              + "\nObserved")
            if r_i == 1:
                ax.set_xlabel("Predicted")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Share of the row (%)")
    cb.set_ticks([0, 0.5, 1.0], labels=["0", "50", "100"])
    cb.outline.set_visible(False)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_alert_transitions(name):
    rows = []
    for fs in FSETS + ["VV"]:
        models = ["cd"] if fs == "VV" else TREES
        cols = [f"{fs}|{m}|{v}" for m in models for v in ("M0", "M1")]
        r = _alert_rows(fs, cols)
        r = r[r.hit]
        for m in models:
            a0, a1 = r[f"{fs}|{m}|M0"] < r.thr, r[f"{fs}|{m}|M1"] < r.thr
            ok0, ok1 = a0 == r.obs, a1 == r.obs
            n = len(r)
            rows.append({"feature_set": fs, "model": m, "n_overpasses": n,
                         "correct_to_wrong": (ok0 & ~ok1).sum() / n * 100,
                         "wrong_to_correct": (~ok0 & ok1).sum() / n * 100})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(ps.width("double") * 0.7, 3.4), layout="constrained")
    pos, ticks = 0, []
    for fs in FSETS + ["VV"]:
        ticks.append((pos, L(fs), True))
        pos += 1
        for _, row in t[t.feature_set == fs].iterrows():
            ax.barh(-pos + 0.18, row.correct_to_wrong, height=0.34, color=ps.VERMILLION)
            ax.barh(-pos - 0.18, row.wrong_to_correct, height=0.34, color=ps.BLUE)
            ticks.append((pos, L(row.model), False))
            pos += 1
    ax.set_yticks([-p for p, _, _ in ticks], [lab for _, lab, _ in ticks])
    for lab, (_, _, hdr) in zip(ax.get_yticklabels(), ticks):
        if hdr:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of contaminated overpasses (%)")
    ax.grid(axis="y", visible=False)
    fig.legend(handles=[Patch(color=ps.VERMILLION, label="Correct alert becomes wrong"),
                        Patch(color=ps.BLUE, label="Wrong alert becomes correct")],
               loc="outside upper center", ncol=2)
    return ps.save_png(fig, name), t


def fig_alert_strength(name):
    e = agg("stage7_events_detectors")
    e = e[e.evaluation == EV]
    cases = [("F3", "xgb"), ("VV", "cd")]
    scen = [SEV_SCEN[q] for q in SEV_Q]
    fig, axes = plt.subplots(2, 2, figsize=(ps.width("double"), 3.8), sharex=True,
                             layout="constrained")
    series = [("M1", ps.MID_GREY, L("M1")),
              ("M3_zscore_default", ps.BLUE, f"{L('M3')}, {L('zscore_default').lower()}"),
              ("M3_selected", ps.ORANGE, f"{L('M3')}, {L('selected').lower()}")]
    for r_i, (fs, mdl) in enumerate(cases):
        g = e[(e.feature_set == fs) & (e.model == mdl)]
        for c_i, (q, lab) in enumerate([("flip_rate_hit", "Flip rate on contaminated\noverpasses (%)"),
                                         ("f1", "Drought alert F1 score (%)")]):
            ax = axes[r_i, c_i]
            if q == "f1":
                h = g[g.quantity == "f1_M0"].set_index("scenario").reindex(scen)
                ax.plot(range(5), h.estimate * 100, color=ps.DARK_GREY, linestyle="--",
                        linewidth=0.9, label=L("M0"))
            for v, c, slab in series:
                h = g[g.quantity == f"{q}_{v}"].set_index("scenario").reindex(scen)
                y = h.estimate.to_numpy() * 100
                ax.errorbar(range(5), y, yerr=_err(h.ci_low.to_numpy() * 100, y,
                                                   h.ci_high.to_numpy() * 100),
                            color=c, marker="o", markersize=3, linewidth=0.9, elinewidth=0.5,
                            capsize=0, label=slab)
            ax.set_ylabel(lab)
            ax.set_xticks(range(5), sev_ticks())
            _panel_name(ax, L(mdl) + ("" if fs == "VV" else f", {L(fs).lower()}"), width=40)
            if r_i == 1:
                ax.set_xlabel("Severity level (percentile)")
    h, lb = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, lb, loc="outside upper center", ncol=4)
    _letters(axes)
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Sensitivity and models
# --------------------------------------------------------------------------

def fig_stress(name):
    s = agg("stage7_stress_summary")
    s = s[(s.evaluation == EV) & (s.extent_pct == 100) & (s.p_c == 0.5)]
    levels = sorted(s.severity_pct.unique())
    h2m = load_config()["v2_study"]["h2_models"]
    panels = [(fs, h2m[fs]) for fs in FSETS] + [("VV", h2m["VV"])]
    fig, axes = plt.subplots(1, 4, figsize=(ps.width("double"), 2.6), sharey=True,
                             layout="constrained")
    for ax, (fs, models) in zip(axes, panels):
        for j, m in enumerate(models):
            g = s[(s.feature_set == fs) & (s.model == m)].set_index("severity_pct").reindex(levels)
            x = np.arange(len(levels)) + (j - (len(models) - 1) / 2) * 0.06
            y = g.D_rel.to_numpy() * 100
            ax.errorbar(x, y, yerr=_err(g.D_rel_ci_low.to_numpy() * 100, y,
                                        g.D_rel_ci_high.to_numpy() * 100),
                        color=ps.V2_MODEL[m], marker=ps.V2_MODEL_MARKER[m], markersize=3,
                        linewidth=0.9, elinewidth=0.5, capsize=0)
        for t in (5, 10):
            ax.axhline(t, color=ps.DARK_GREY, linewidth=0.6, linestyle="--" if t == 5 else ":")
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xticks(range(len(levels)), [f"P{q}" for q in levels])
        _panel_name(ax, L(fs), inside=True, width=28)
    axes[0].set_ylabel("Damage relative to clean RMSE (%)")
    fig.supxlabel("Stress severity level (percentile); extent P100; half of the overpasses "
                  "contaminated", fontsize=8)
    handles = _model_handles(TREES + ["cd"]) + [
        Line2D([], [], color=ps.DARK_GREY, linestyle="--", label="5% of clean RMSE"),
        Line2D([], [], color=ps.DARK_GREY, linestyle=":", label="10% of clean RMSE")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4,
               title="Sensitivity analysis", title_fontsize=7)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_model_comparison(name):
    o = agg("stage7_models_outer")
    o = o[o.evaluation == EV]
    order = []
    for fs in FSETS + ["VV"]:
        order.append((fs, None))
        order += [(fs, m) for m in (["cd"] if fs == "VV" else MODELS5)]
    ys = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(ps.width("double") * 0.72, 4.3), layout="constrained")
    for y, (fs, m) in zip(ys, order):
        if m is None:
            continue
        g = o[(o.feature_set == fs) & (o.model == m)].set_index("quantity")
        for v, c, dy in (("rmse_M0", ps.V2_VARIANT["M0"], 0.14),
                         ("rmse_M1", ps.V2_VARIANT["M1"], -0.14)):
            e = g.loc[v]
            ax.plot([e.ci_low, e.ci_high], [y + dy, y + dy], color=c, linewidth=0.7)
            ax.plot(e.estimate, y + dy, marker="o", color=c, markersize=3.5)
        share = g.loc["rmse_M0"].selected_share
        if share > 0:
            ax.text(g.loc["rmse_M0"].ci_high + 0.002, y, f"inner-selected in {share * 5:.0f} of 5 folds",
                    fontsize=7, va="center", color=ps.DARK_GREY)
    ax.set_yticks(ys, [L(fs) if m is None else L(m) for fs, m in order])
    for lab, (fs, m) in zip(ax.get_yticklabels(), order):
        if m is None:
            lab.set_fontweight("bold")
        elif m == "ridge":
            lab.set_fontstyle("italic")
            lab.set_color(ps.DARK_GREY)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Outer {L('RMSE')}")
    fig.legend(handles=[Line2D([], [], marker="o", color=ps.V2_VARIANT[v], label=L(v))
                        for v in ("M0", "M1")]
               + [Line2D([], [], color="none", label="Italic: ridge regression (weak use of radar)")],
               loc="outside lower center", ncol=3)
    return ps.save_png(fig, name)


def _within_station_r():
    cols = [f"{fs}|{m}|M0" for fs in FSETS for m in MODELS5] + ["VV|cd|M0"]
    r = proc("stage7_rows_models.csv.gz",
             usecols=["station_id", "evaluation", "seed", "scenario", "sm"] + cols)
    r = r[(r.evaluation == EV) & (r.scenario == 0) & (r.seed == 0)]
    out = []
    for c in cols:
        fs, m, _ = c.split("|")
        rr = r.groupby("station_id").apply(
            lambda g: g.sm.corr(g[c]) if g[c].std() > 0 else np.nan)
        out.append({"feature_set": fs, "model": m, "within_r": float(rr.mean())})
    return pd.DataFrame(out)


def fig_ridge_diagnostic(name):
    w = _within_station_r()
    o = agg("stage7_models_outer")
    o = o[(o.evaluation == EV) & (o.quantity == "D")][["feature_set", "model", "estimate",
                                                       "ci_low", "ci_high"]]
    d = w.merge(o, on=["feature_set", "model"])
    marks = {"F2": "o", "F3": "s", "F4": "^", "VV": "P"}
    fig, ax = plt.subplots(figsize=(ps.width("single"), 3.2), layout="constrained")
    for _, r in d.iterrows():
        y = r.estimate * MILLI
        ax.errorbar(r.within_r, y, yerr=_err(np.array([r.ci_low * MILLI]), np.array([y]),
                                             np.array([r.ci_high * MILLI])),
                    marker=marks[r.feature_set], color=ps.V2_MODEL[r.model], markersize=3.3,
                    elinewidth=0.4, capsize=0, linestyle="none")
    ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
    ax.set_xlabel("Mean correlation within stations between\nclean prediction and observation")
    ax.set_ylabel(L("D_milli"))
    h = [Patch(color=ps.V2_MODEL[m], label=L(m)) for m in MODELS5 + ["cd"]]
    h += [Line2D([], [], marker=marks[f], color=ps.DARK_GREY, linestyle="none", label=L(f))
          for f in FSETS]
    fig.legend(handles=h, loc="outside lower center", ncol=2)
    return ps.save_png(fig, name), d


def fig_hexbin(name):
    c0, c1 = "F3|xgb|M0", "F3|xgb|M1"
    r = proc("stage7_rows_models_F3.csv.gz",
             usecols=["evaluation", "seed", "scenario", "sm", "inj_VV", "inj_VH", c0, c1])
    r = r[(r.evaluation == EV) & (r.scenario == SEV_SCEN[90]) & (r.inj_VV | r.inj_VH)]
    lim = (0, 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double") * 0.72, 2.6), sharex=True,
                             sharey=True, layout="constrained")
    for ax, (c, v) in zip(axes, [(c0, "M0"), (c1, "M1")]):
        hb = ax.hexbin(r.sm, r[c], gridsize=45, extent=(*lim, *lim), cmap="Blues", mincnt=1,
                       bins="log", linewidths=0)
        ax.plot(lim, lim, color=ps.DARK_GREY, linewidth=0.5)
        ax.set(xlim=lim, ylim=lim, xlabel="Observed soil moisture (m³/m³)")
        ax.set_aspect("equal")
        _panel_name(ax, L(v))
    axes[0].set_ylabel("Predicted soil moisture (m³/m³)")
    cb = fig.colorbar(hb, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Overpasses per cell (log scale)")
    cb.outline.set_visible(False)
    _letters(axes)
    return ps.save_png(fig, name), len(r)


def fig_station_rmse(name):
    st = proc("stage7_models_station_sums_F3.csv.gz")
    st = st[(st.model == "xgb") & st.evaluation.isin(["USCRN_cv", "OZNET_cv"])]
    s = st.groupby(["evaluation", "station_id", "variant"])[["n", "e2"]].sum().reset_index()
    s["rmse"] = np.sqrt(s.e2 / s.n)
    fig, ax = plt.subplots(figsize=(ps.width("single"), 2.5), layout="constrained")
    pos, data, cols, ticks = [], [], [], []
    for i, (ev, net) in enumerate([("USCRN_cv", "USCRN"), ("OZNET_cv", "OZNET")]):
        for k, v in enumerate(["M0", "M1"]):
            data.append(s[(s.evaluation == ev) & (s.variant == v)].rmse.to_numpy())
            pos.append(i * 1.0 + (k - 0.5) * 0.36)
            cols.append(ps.V2_VARIANT[v])
        ticks.append((i, f"{L(net)}\n({s[s.evaluation == ev].station_id.nunique()} stations)"))
    bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=True,
                    medianprops={"color": ps.BLACK, "linewidth": 0.9},
                    flierprops={"markersize": 2, "markeredgewidth": 0.4})
    for p, c in zip(bp["boxes"], cols):
        p.set(facecolor=c, edgecolor=ps.DARK_GREY, linewidth=0.6)
    for k in ("whiskers", "caps"):
        for wl in bp[k]:
            wl.set(color=ps.DARK_GREY, linewidth=0.6)
    ax.set_xticks([t for t, _ in ticks], [lab for _, lab in ticks])
    ax.set_ylabel(f"Station {L('RMSE')}")
    _nogrid_x(ax)
    ax.legend(handles=[Patch(color=ps.V2_VARIANT[v], label=L(v)) for v in ("M0", "M1")],
              loc="upper right")
    return ps.save_png(fig, name)


# --------------------------------------------------------------------------
# Land cover and conditions
# --------------------------------------------------------------------------

def fig_landcover(name):
    t = agg("stage7_landcover_summary")
    t = t[(t.evaluation == EV) & (t.feature_set == "F3") & (t.model == "xgb")]
    fig, axes = plt.subplots(1, 2, figsize=(ps.width("double"), 2.7), layout="constrained")
    x = np.arange(len(LC_ORDER))
    d = t[t.quantity == "D"].set_index("landcover_class").reindex(LC_ORDER)
    y = d.estimate.to_numpy() * MILLI
    desc = d.descriptive_only.to_numpy(bool)
    ax = axes[0]
    for xi, yi, de, lo, hi, n in zip(x, y, desc, d.ci_low * MILLI, d.ci_high * MILLI,
                                     d.n_stations):
        ax.bar(xi, yi, width=0.6, color="white" if de else ps.V2_MODEL["xgb"],
               edgecolor=ps.V2_MODEL["xgb"], hatch="///" if de else None, linewidth=0.6)
        top = yi if de else hi
        if not de:
            ax.errorbar(xi, yi, yerr=[[yi - lo], [hi - yi]], fmt="none", ecolor=ps.BLACK,
                        elinewidth=0.5, capsize=0)
        ax.text(xi, max(top, 0) + 0.06, f"n = {int(n)}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
    ax.set_ylabel(L("D_milli"))
    ax = axes[1]
    w = 0.13
    combos = [(det, meth) for det in H2DET for meth in ("M3", "M3b")]
    for k, (det, meth) in enumerate(combos):
        g = t[(t.quantity == "G") & (t.variant == f"{meth}_{det}")].set_index(
            "landcover_class").reindex(LC_ORDER)
        yy = g.estimate.to_numpy() * MILLI
        c = ps.V2_DETECTOR[det]
        xx = x + (k - 2.5) * w
        ax.bar(xx, yy, width=w, color=c if meth == "M3" else "white", edgecolor=c, linewidth=0.6)
        ok = ~g.descriptive_only.to_numpy(bool)
        ax.errorbar(xx[ok], yy[ok], yerr=_err(g.ci_low.to_numpy()[ok] * MILLI, yy[ok],
                                              g.ci_high.to_numpy()[ok] * MILLI),
                    fmt="none", ecolor=ps.BLACK, elinewidth=0.4, capsize=0)
    ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
    ax.set_ylabel(L("G_milli"))
    for a in axes:
        a.set_xticks(x, [LC_LABEL[c] for c in LC_ORDER], rotation=20, ha="right")
        _nogrid_x(a)
    h = [Patch(color=ps.V2_DETECTOR[dd], label=L(dd)) for dd in H2DET]
    h += [Patch(facecolor=ps.DARK_GREY, label=L("fill")),
          Patch(facecolor="white", edgecolor=ps.DARK_GREY, label=L("discard")),
          Patch(facecolor="white", edgecolor=ps.V2_MODEL["xgb"], hatch="///",
                label="Fewer than 5 stations: descriptive only")]
    fig.legend(handles=h, loc="outside upper center", ncol=3)
    _letters(axes)
    return ps.save_png(fig, name)


FACTOR_LEVELS = {
    "sm_state": [("below or at median", "Drier than median"), ("above median", "Wetter than median")],
    "rain": [("rest", "No recent heavy rain"), ("wet (after rain)", "After heavy rain")],
    "ndvi_tercile": [("low", "Low NDVI"), ("mid", "Middle NDVI"), ("high", "High NDVI")],
    "season": [("Jan-Apr", "Jan to Apr"), ("May-Aug", "May to Aug"), ("Sep-Dec", "Sep to Dec")]}


def _conditions(name, factors):
    s = agg("stage7_subgroups_metrics")
    s = s[(s.evaluation == EV) & (s.scenario == 0) & (s.quantity == "D")]
    models = [("F3", m) for m in TREES] + [("VV", "cd")]
    fig, axes = plt.subplots(1, len(factors), figsize=(ps.width("double"), 2.6), sharey=True,
                             layout="constrained")
    for ax, fac in zip(axes, factors):
        lv = FACTOR_LEVELS[fac]
        x = np.arange(len(lv))
        w = 0.8 / len(models)
        for k, (fs, m) in enumerate(models):
            g = s[(s.feature_set == fs) & (s.model == m) & (s.factor == fac)].set_index("level")
            g = g.reindex([a for a, _ in lv])
            y = g.estimate.to_numpy() * MILLI
            xx = x + (k - (len(models) - 1) / 2) * w
            ax.bar(xx, y, width=w, color=ps.V2_MODEL[m])
            ax.errorbar(xx, y, yerr=_err(g.ci_low.to_numpy() * MILLI, y,
                                         g.ci_high.to_numpy() * MILLI),
                        fmt="none", ecolor=ps.BLACK, elinewidth=0.5, capsize=0)
        ax.axhline(0, color=ps.DARK_GREY, linewidth=0.5)
        ax.set_xticks(x, [b for _, b in lv])
        _nogrid_x(ax)
    axes[0].set_ylabel(L("D_milli"))
    h = [Patch(color=ps.V2_MODEL[m], label=L(m) + (f", {L('F3').lower()}" if fs != "VV" else ""))
         for fs, m in models]
    fig.legend(handles=h, loc="outside upper center", ncol=3, title="Exploratory analysis",
               title_fontsize=7)
    _letters(axes)
    return ps.save_png(fig, name)


def fig_conditions_sm_rain(name):
    return _conditions(name, ["sm_state", "rain"])


def fig_conditions_ndvi_season(name):
    return _conditions(name, ["ndvi_tercile", "season"])
