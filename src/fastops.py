"""Faster, numerically identical versions of per-station operations.

Each function reproduces an existing function exactly (same medians and
rolling medians, computed with pandas' compiled group operations instead of
a Python function per station). ``verify_fastops`` checks the equality on
the real data; the Stage 7 detector runs call it before starting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def relative_backscatter_fast(df: pd.DataFrame) -> pd.DataFrame:
    """Same as data.add_relative_backscatter (robust, MAD-clipped median)."""
    cfg = load_config()["relative_backscatter"]
    clip, min_obs = float(cfg["clip_mad"]), int(cfg["min_obs"])
    out = df.copy()
    st = out["station_id"]
    for c in cfg["columns"]:
        x = out[c]
        g = x.groupby(st)
        cnt = g.transform("count")
        med = g.transform("median")
        dev = (x - med).abs()
        mad = 1.4826 * dev.groupby(st).transform("median")
        keep = (mad <= 0) | (dev <= clip * mad)
        ref = x.where(keep).groupby(st).transform("median")
        ref = ref.where(cnt >= min_obs)
        out[f"r{c}"] = x - ref
    return out


def derived_features_fast(df: pd.DataFrame) -> pd.DataFrame:
    """Same as data.add_derived_features."""
    out = df.copy()
    out["VHVV"] = out["VH"] - out["VV"]
    return relative_backscatter_fast(out)


def f4_features_fast(df: pd.DataFrame) -> pd.DataFrame:
    """Same as stage7_models.add_f4_features."""
    f4 = load_config()["v2_study"]["feature_sets"]["F4"]
    w, fill = int(f4["past_window"]), float(f4["fill_missing_past"])
    out = df.copy()
    order = np.lexsort((out["t"].to_numpy(), out["station_id"].to_numpy()))
    s = out.iloc[order]
    key = s["station_id"].to_numpy()
    for p in ("VV", "VH"):
        r = s[f"r{p}"]
        prev = r.groupby(key).shift(1)
        med = (prev.groupby(key).rolling(w, min_periods=1).median()
               .reset_index(level=0, drop=True).reindex(prev.index))
        prev_f = prev.fillna(fill)
        cols = {f"r{p}_prev": prev_f, f"d{p}": r - prev_f, f"r{p}_med5": med.fillna(fill)}
        for c, v in cols.items():
            arr = np.empty(len(out))
            arr[order] = v.to_numpy()
            out[c] = arr
    return out


def derive_fast(df: pd.DataFrame, fset: str) -> pd.DataFrame:
    """Same as stage7_models.derive."""
    out = derived_features_fast(df)
    return f4_features_fast(out) if fset == "F4" else out


def fill_fast(df: pd.DataFrame, flags: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
    """Same as rfi.fill."""
    from . import rfi

    k = load_config()["fill"]["k"] if k is None else k
    out = df.copy()
    order, _ = rfi._sorted_view(df)
    st = df["station_id"].to_numpy()[order]
    for p in rfi.POLS:
        x = df[p].to_numpy(float)[order]
        f = flags[f"flag_{p}"].to_numpy()[order]
        clean = pd.Series(np.where(f, np.nan, x))
        cl = clean[~f]
        rm = (cl.groupby(st[~f]).rolling(k, min_periods=1).median()
              .reset_index(level=0, drop=True))
        carried = pd.Series(np.nan, index=clean.index)
        carried[rm.index] = rm.to_numpy()
        carried = carried.groupby(st).ffill()
        fallback = clean.groupby(st).transform("median")
        rep = carried.fillna(fallback).to_numpy()
        new = np.where(f, rep, x)
        col = np.empty(len(x))
        col[order] = new
        filled = np.zeros(len(x), bool)
        filled[order] = f
        out[p] = col
        out[f"filled_{p}"] = filled
    return out


def forest_proba(model, X: np.ndarray) -> np.ndarray:
    """Positive-class probability of a RandomForestClassifier, as
    predict_proba[:, 1] (per-tree class fractions averaged in tree order)."""
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    vals = getattr(model, "_proba_cache", None)
    if vals is None:
        vals = []
        for est in model.estimators_:
            v = est.tree_.value[:, 0, :]
            vals.append(v / v.sum(axis=1, keepdims=True))
        model._proba_cache = vals
    out = np.zeros((X32.shape[0], vals[0].shape[1]))
    for est, v in zip(model.estimators_, vals):
        out += v[est.tree_.apply(X32)]
    out /= len(model.estimators_)
    return out[:, 1]


def verify_fastops(n_flag_patterns: int = 5) -> None:
    """Assert that every fast function equals its original on the real data."""
    from . import rfi
    from .config import rng
    from .data import add_derived_features, load_matchups
    from .stage7_models import add_f4_features

    m = load_matchups()
    a, b = add_derived_features(m), derived_features_fast(m)
    for c in ("VHVV", "rVV", "rVH"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c
    fa, fb = add_f4_features(a), f4_features_fast(a)
    for c in ("rVV_prev", "rVH_prev", "dVV", "dVH", "rVV_med5", "rVH_med5"):
        assert np.array_equal(fa[c].to_numpy(), fb[c].to_numpy(), equal_nan=True), c
    g = rng("verify_fastops")
    for i in range(n_flag_patterns):
        share = [0.05, 0.25, 0.5, 0.9, 0.99][i % 5]
        flags = pd.DataFrame({f"flag_{p}": g.random(len(m)) < share for p in rfi.POLS},
                             index=m.index)
        x, y = rfi.fill(m, flags), fill_fast(m, flags)
        for p in rfi.POLS:
            assert np.array_equal(x[p].to_numpy(), y[p].to_numpy(), equal_nan=True), (p, share)
    print("fastops verified: identical to the original functions")
