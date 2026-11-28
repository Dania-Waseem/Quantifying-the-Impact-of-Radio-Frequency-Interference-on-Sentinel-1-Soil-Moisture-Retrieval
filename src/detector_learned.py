"""Stronger RFI detectors as mitigation baselines (H3), declared in
``config.yaml`` under ``v2_study.detectors`` and ``v2_study.h3``.

The learned detectors are standard classifiers (logistic regression,
histogram gradient boosting, random forest) used as stronger mitigation
baselines; they are not a new detector contribution. The public OpenSAR
Insight RFI model needs range-compressed complex Level-0 input and cannot
run on station-level GRD backscatter, so it is not included.

Phase A (per outer split, ``train_detectors``): injected copies of the
training stations, inner station-grouped selection of thresholds and of
the "selected" stronger detector (highest inner F1), final fits.

Phase B (per outer split and feature set, ``run_detectors``): over the full
injection grid with the Stage 3 seeds, fill (M3) and discard (M3b) with
every detector, predictions with the Prompt 2 models. Saved per station,
pooled over seeds, by severity level and by extent level; detection counts
per station and severity level; per-row predictions for the 7 Stage 4
row-level scenarios.
"""

from __future__ import annotations

import time
from itertools import product

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import rfi
from .config import derive_seed, load_config, path, rng
from .data import load_matchups, robust_median
from .experiment import GZIP, SUM_COLS, _station_sums, evaluation_splits
from .fastops import derive_fast as derive
from .fastops import fill_fast, forest_proba
from .stage7_models import (FAMILIES, _row_level_settings, features, model_path,
                            predict)

POLS = ("VV", "VH")
Z_COLS = [f"z{w}_{x}" for x in ("VV", "VH", "VHVV") for w in (5, 10, 20)]
ALL_COLS = Z_COLS + ["dmed_VV", "dmed_VH", "dmed_VHVV", "angle", "ndvi"]
LEARNED = ["logistic", "gbc", "rfc"]
STRONGER = ["zscore_grid"] + LEARNED
DETECTORS = ["zscore_default", "zscore_grid", "logistic", "gbc", "rfc", "oracle"]


def dcfg() -> dict:
    return load_config()["v2_study"]["detectors"]


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def detector_features(df: pd.DataFrame) -> pd.DataFrame:
    """Detector features from past overpasses of each station (see config)."""
    det = load_config()["detection"]
    floor, minh = det["mad_floor_db"], det["min_history"]
    order, start = rfi._sorted_view(df)
    series = {"VV": df["VV"].to_numpy(float), "VH": df["VH"].to_numpy(float)}
    series["VHVV"] = series["VH"] - series["VV"]
    st = df["station_id"].to_numpy()
    out = {}
    for name, x in series.items():
        xs = x[order]
        for w in (5, 10, 20):
            win = rfi._past_windows(xs, start, w)
            cnt = np.isfinite(win).sum(axis=1)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(win, axis=1)
                    mad = np.nanmedian(np.abs(win - med[:, None]), axis=1)
                z = (xs - med) / np.maximum(1.4826 * mad, floor)
            z = np.where(cnt >= minh, z, 0.0)
            col = np.empty(len(xs))
            col[order] = np.nan_to_num(z)
            out[f"z{w}_{name}"] = col
        ref = pd.Series(x).groupby(st).transform(lambda s: robust_median(s.to_numpy()))
        out[f"dmed_{name}"] = x - ref.to_numpy()
    out["angle"] = df["angle"].to_numpy(float)
    out["ndvi"] = df["ndvi"].to_numpy(float)
    return pd.DataFrame(out, index=df.index)[ALL_COLS]


def make_classifier(name: str, seed: int):
    p = dcfg()["learned"][name]
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(**p))
    if name == "gbc":
        return HistGradientBoostingClassifier(**p, early_stopping=False, random_state=seed)
    if name == "rfc":
        return RandomForestClassifier(**p, random_state=seed, n_jobs=1)
    raise ValueError(name)


def cols_for(name: str) -> list[str]:
    return Z_COLS if name == "logistic" else ALL_COLS


def proba(model, X: np.ndarray) -> np.ndarray:
    """Positive-class probability (fast and identical for random forests)."""
    if isinstance(model, RandomForestClassifier):
        return forest_proba(model, X)
    return model.predict_proba(X)[:, 1]


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def _counts(truth, pred):
    return int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())


# --------------------------------------------------------------------------
# Phase A: training and inner selection
# --------------------------------------------------------------------------

def training_copies(train: pd.DataFrame, ev: str, k: int):
    """Injected copies of the training stations with labels and z-score flags."""
    grid = rfi.injection_grid(verbose=False)
    zg = dcfg()["zscore_grid"]
    offset = load_config()["rfi_aware_training"]["seed_offset"]
    stations = np.sort(train["station_id"].unique())
    X, y, grp, zflags = [], {p: [] for p in POLS}, [], {}
    for c in range(int(dcfg()["n_train_copies"])):
        g = rng("detector_train", offset, ev, k, c)
        draw = pd.DataFrame({"station_id": stations,
                             "sev": g.choice(grid["severity_q"], len(stations)),
                             "rho": g.choice(grid["extent"], len(stations)),
                             "pc": g.choice(grid["p_c"], len(stations)),
                             "pol": g.choice(np.array(grid["polarisation"], dtype=object),
                                             len(stations))})
        d = train[["station_id"]].merge(draw, on="station_id", how="left")
        sir = {p: d["sev"].map(lambda q: grid["sir"][q][p]).to_numpy() for p in POLS}
        obs = rfi.inject(train, sir, d["rho"].to_numpy(), d["pc"].to_numpy(),
                         d["pol"].to_numpy(), g)
        X.append(detector_features(obs).to_numpy(float))
        for p in POLS:
            y[p].append(obs[f"inj_{p}"].to_numpy(bool))
        grp.append(obs["station_id"].to_numpy())
        for w, tau in product(zg["window"], zg["tau"]):
            fl = rfi.detect(obs, tau=tau, w=w)
            for p in POLS:
                zflags.setdefault((w, tau, p), []).append(fl[f"flag_{p}"].to_numpy(bool))
    return (np.vstack(X), {p: np.concatenate(v) for p, v in y.items()}, np.concatenate(grp),
            {k_: np.concatenate(v) for k_, v in zflags.items()})


def _train_task(ev: str, k: int, train: pd.DataFrame) -> list[dict]:
    from threadpoolctl import threadpool_limits

    cfg = dcfg()
    thr_grid = cfg["probability_thresholds"]
    with threadpool_limits(1):
        X, y, grp, zflags = training_copies(train, ev, k)
        ix = {c: i for i, c in enumerate(ALL_COLS)}
        gkf = GroupKFold(n_splits=int(cfg["inner_folds"]), shuffle=True,
                         random_state=derive_seed("det_inner", ev, k) % (2**31))
        inner = list(gkf.split(X, groups=grp))
        rows = []
        # z-score detectors (no training): pooled F1 over both polarisations.
        zd = cfg["zscore_default"]
        best_z = None
        for (w, tau) in sorted({(a, b) for a, b, _ in zflags}):
            tp = fp = fn = 0
            for p in POLS:
                a, b, c_ = _counts(y[p], zflags[(w, tau, p)])
                tp, fp, fn = tp + a, fp + b, fn + c_
            f1 = _f1(tp, fp, fn)
            is_def = (w == zd["window"] and tau == zd["tau"])
            rows.append({"detector": "zscore_grid", "window": w, "threshold": tau,
                         "inner_f1": f1, "inner_precision": tp / max(tp + fp, 1),
                         "inner_recall": tp / max(tp + fn, 1), "is_default": is_def})
            if best_z is None or f1 > best_z[2]:
                best_z = (w, tau, f1)
        # Learned detectors: out-of-fold probabilities on inner validation.
        best = {}
        for name in LEARNED:
            cidx = [ix[c] for c in cols_for(name)]
            oof = {p: np.zeros(len(grp)) for p in POLS}
            for j, (tr, va) in enumerate(inner):
                for p in POLS:
                    m = make_classifier(name, derive_seed("det_inner_fit", ev, k, name, p, j))
                    m.fit(X[np.ix_(tr, cidx)], y[p][tr])
                    oof[p][va] = proba(m, X[np.ix_(va, cidx)])
            bt = None
            for thr in thr_grid:
                tp = fp = fn = 0
                for p in POLS:
                    a, b, c_ = _counts(y[p], oof[p] >= thr)
                    tp, fp, fn = tp + a, fp + b, fn + c_
                f1 = _f1(tp, fp, fn)
                rows.append({"detector": name, "window": np.nan, "threshold": thr,
                             "inner_f1": f1, "inner_precision": tp / max(tp + fp, 1),
                             "inner_recall": tp / max(tp + fn, 1), "is_default": False})
                if bt is None or f1 > bt[1]:
                    bt = (thr, f1)
            best[name] = bt
            (path("models") / "stage7_detectors").mkdir(parents=True, exist_ok=True)
            for p in POLS:
                m = make_classifier(name, derive_seed("det_fit", ev, k, name, p))
                m.fit(X[:, cidx], y[p])
                joblib.dump(m, path("models") / "stage7_detectors" / f"{ev}_fold{k}_{name}_{p}.joblib")
        cand = {"zscore_grid": best_z[2], **{n: best[n][1] for n in LEARNED}}
        sel = max(cand, key=cand.get)
        t = pd.DataFrame(rows)
        t["chosen"] = False
        t.loc[(t.detector == "zscore_grid") & (t.window == best_z[0]) & (t.threshold == best_z[1]),
              "chosen"] = True
        for n in LEARNED:
            t.loc[(t.detector == n) & (t.threshold == best[n][0]), "chosen"] = True
        t = t.assign(evaluation=ev, fold=k, selected_detector=sel, n_train_rows=len(grp),
                     n_train_stations=len(set(grp)))
    return t.to_dict("records")


def train_detectors(n_jobs: int | None = None) -> pd.DataFrame:
    """Phase A for every outer split; writes data/processed/stage7_detector_selection.csv."""
    n_jobs = load_config()["experiment"]["n_jobs"] if n_jobs is None else n_jobs
    splits = evaluation_splits(load_matchups())
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, max_nbytes=None)(
        delayed(_train_task)(ev, k, tr) for ev, k, tr, _ in splits)
    t = pd.DataFrame([r for x in res for r in x])
    t.to_csv(path("processed") / "stage7_detector_selection.csv", index=False)
    print(f"detectors trained and selected in {time.time() - t0:.0f} s")
    return t


# --------------------------------------------------------------------------
# Phase B: fill and discard with every detector over the full grid
# --------------------------------------------------------------------------

def _flags(obs: pd.DataFrame, choice: dict, dets: dict) -> dict[str, pd.DataFrame]:
    """Flags of every detector for one observed series."""
    out = {"zscore_default": rfi.detect(obs, tau=dcfg()["zscore_default"]["tau"],
                                        w=dcfg()["zscore_default"]["window"])}
    out["zscore_grid"] = rfi.detect(obs, tau=choice["zscore_grid"][1], w=choice["zscore_grid"][0])
    F = detector_features(obs)
    for name in LEARNED:
        Xc = F[cols_for(name)].to_numpy(float)
        out[name] = pd.DataFrame({f"flag_{p}": proba(dets[(name, p)], Xc) >= choice[name]
                                  for p in POLS}, index=obs.index)
    out["oracle"] = pd.DataFrame({f"flag_{p}": obs[f"inj_{p}"].to_numpy(bool) for p in POLS},
                                 index=obs.index)
    return out


def fill_safe(obs: pd.DataFrame, flags: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """rfi.fill, but a value with nothing to fill from (every overpass of the
    station flagged in that polarisation) keeps its observed value. The rolling
    z-score never flags the first overpasses of a station, so this cannot occur
    with the v1 detector; it can with a learned detector. Returns the filled
    series and the number of values left unfilled."""
    f = fill_fast(obs, flags)
    n = 0
    for p in POLS:
        nan = f[p].isna() & obs[p].notna()
        if nan.any():
            f.loc[nan, p] = obs.loc[nan, p]
            f.loc[nan, f"filled_{p}"] = False
            n += int(nan.sum())
    return f, n


def _choice(sel: pd.DataFrame, ev: str, k: int) -> tuple[dict, str]:
    s = sel[(sel.evaluation == ev) & (sel.fold == k) & sel.chosen]
    z = s[s.detector == "zscore_grid"].iloc[0]
    ch = {"zscore_grid": (int(z.window), float(z.threshold))}
    for n in LEARNED:
        ch[n] = float(s[s.detector == n].iloc[0].threshold)
    return ch, s["selected_detector"].iloc[0]


def _det_task(ev: str, k: int, test: pd.DataFrame, fset: str, sel_model: str,
              include_cd: bool, record_detection: bool) -> dict:
    from threadpoolctl import threadpool_limits

    cfg = load_config()
    grid = rfi.injection_grid(verbose=False)
    n_seeds = cfg["n_seeds"]
    rowlevel = _row_level_settings()
    sel = pd.read_csv(path("processed") / "stage7_detector_selection.csv")
    choice, sel_det = _choice(sel, ev, k)
    cols = features(fset)
    with threadpool_limits(1):
        dets = {(n, p): joblib.load(path("models") / "stage7_detectors" / f"{ev}_fold{k}_{n}_{p}.joblib")
                for n in LEARNED for p in POLS}
        models = {fam: joblib.load(model_path(ev, fset, fam, k)) for fam in FAMILIES}
        if include_cd:
            cd = joblib.load(path("models") / "stage2" / f"{ev}_VV_cd_fold{k}.joblib")
        clean = derive(test, fset)
        X0 = clean[cols].to_numpy(float)
        y = clean["sm"].to_numpy(float)
        st = clean["station_id"].to_numpy()
        labels = pd.unique(st)
        pos = pd.Series(np.arange(len(clean)), index=clean.index)
        p0 = {fam: predict(m, X0) for fam, m in models.items()}
        p0["selected"] = p0[sel_model]
        if include_cd:
            p0["cd"] = cd.predict(clean)
        names = list(p0)

        def pred_all(x: pd.DataFrame) -> dict:
            """Predictions of every model on a derived input (rows aligned to x)."""
            ipos = pos[x.index].to_numpy()
            X1 = x[cols].to_numpy(float)
            same = (X1 == X0[ipos]).all(axis=1)
            # Rows whose features are undefined (after discarding, a station with
            # fewer than min_obs retained overpasses has no reference median, so
            # its relative backscatter is missing) get no prediction, like
            # discarded rows; they are excluded from the error sums.
            valid = np.isfinite(X1).all(axis=1)
            todo = ~same & valid
            out = {}
            for fam, m in models.items():
                p = p0[fam][ipos].copy()
                if todo.any():
                    p[todo] = predict(m, X1[todo])
                p[~valid] = np.nan
                out[fam] = p
            out["selected"] = out[sel_model]
            if include_cd:
                out["cd"] = cd.predict(x)
            return out

        def pred_batch(inputs: dict[str, pd.DataFrame]) -> dict[str, dict]:
            """Same predictions as pred_all for several inputs, with one call per
            model on the stacked changed rows (avoids the per-call overhead)."""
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
            pall = {fam: (predict(m, Xall) if off else np.empty(0)) for fam, m in models.items()}
            out = {}
            for name, (ipos, valid, todo, o) in meta.items():
                res = {}
                for fam in models:
                    p = p0[fam][ipos].copy()
                    p[todo] = pall[fam][o:o + len(todo)]
                    p[~valid] = np.nan
                    res[fam] = p
                res["selected"] = res[sel_model]
                if include_cd:
                    res["cd"] = cd.predict(inputs[name])
                out[name] = res
            return out

        def full(p, ipos):
            f = np.full(len(clean), np.nan)
            f[ipos] = p
            return f

        sev_rank = {q: i + 1 for i, q in enumerate(grid["severity_q"])}
        ext_rank = {round(e, 6): i + 1 for i, e in enumerate(grid["extent"])}
        acc = {}           # (factor, level, model, variant) -> station sums
        unfillable = {}    # detector -> values with nothing to fill from
        detc = {}          # (severity level, detector, pol) -> station counts tp, fp, fn, tn
        rows = []

        codes = pd.Series(np.arange(len(labels)), index=labels)[st].to_numpy()
        n_lab = len(labels)

        def station_sums_fast(p):
            """Per-station sums in SUM_COLS order (rows with missing p skipped)."""
            ok = np.isfinite(p)
            c, yy, pp = codes[ok], y[ok], p[ok]
            e = pp - yy
            cols_ = (np.ones_like(e), e, e * e, np.abs(e), yy, yy * yy, pp, pp * pp, yy * pp)
            return np.column_stack([np.bincount(c, weights=v, minlength=n_lab) for v in cols_])

        def add(levels: dict, name, variant, p):
            S = station_sums_fast(p)
            for factor, level in levels.items():
                a = acc.setdefault((factor, level, name, variant), np.zeros((n_lab, len(SUM_COLS))))
                a += S
        for q, rho, pc, pol in product(grid["severity_q"], grid["extent"], grid["p_c"],
                                       grid["polarisation"]):
            lv = {"severity": sev_rank[q], "extent": ext_rank[round(rho, 6)]}
            for s in range(n_seeds):
                g = rng("test_injection", ev, k, q, rho, pc, pol, s)
                obs = rfi.inject(test, grid["sir"][q], rho, pc, pol, g)
                fl = _flags(obs, choice, dets)
                fl["selected"] = fl[sel_det]
                inputs = {"M1": derive(obs, fset)}
                kept_ix = {}
                for dn in DETECTORS:
                    filled, n_unf = fill_safe(obs, fl[dn])
                    unfillable[dn] = unfillable.get(dn, 0) + n_unf
                    inputs[f"M3_{dn}"] = derive(filled, fset)
                    kept = rfi.discard(obs, fl[dn])
                    kept_ix[dn] = pos[kept.index].to_numpy()
                    inputs[f"M3b_{dn}"] = derive(kept, fset)
                preds = pred_batch(inputs)
                variants = {"M1": preds["M1"]}
                for dn in DETECTORS:
                    ipos = kept_ix[dn]
                    variants[f"M3_{dn}"] = preds[f"M3_{dn}"]
                    variants[f"M3b_{dn}"] = {n: full(v, ipos) for n, v in preds[f"M3b_{dn}"].items()}
                    variants[f"M0_kept_{dn}"] = {n: full(p0[n][ipos], ipos) for n in names}
                for vname, pv in variants.items():
                    for n, p in pv.items():
                        add(lv, n, vname, p)
                if record_detection:
                    for dn in DETECTORS:
                        for p in POLS:
                            tr = obs[f"inj_{p}"].to_numpy(bool)
                            pr = fl[dn][f"flag_{p}"].to_numpy(bool)
                            m = np.column_stack([tr & pr, ~tr & pr, tr & ~pr, ~tr & ~pr]).astype(float)
                            c = detc.setdefault((lv["severity"], dn, p), np.zeros((len(labels), 4)))
                            for j in range(4):
                                c[:, j] += np.bincount(codes, weights=m[:, j], minlength=len(labels))
                if (q, float(rho), float(pc), pol) in rowlevel:
                    r = clean[["network", "station_id", "t", "sm", "ndvi", "lc", "vh_low"]].copy()
                    r["evaluation"], r["fold"], r["seed"] = ev, k, s
                    r["scenario"] = rowlevel[(q, float(rho), float(pc), pol)]
                    for pp in POLS:
                        r[f"inj_{pp}"] = obs[f"inj_{pp}"].to_numpy()
                    for n in names:
                        fs = "VV" if n == "cd" else fset
                        r[f"{fs}|{n}|M0"] = p0[n].astype("float32")
                        for vname in ["M1"] + [f"M3_{d}" for d in DETECTORS] + [f"M3b_{d}" for d in DETECTORS]:
                            r[f"{fs}|{n}|{vname}"] = variants[vname][n].astype("float32")
                    rows.append(r)
        sums = []
        for (factor, level, n, vname), a in acc.items():
            t = pd.DataFrame(a, columns=SUM_COLS)
            t.insert(0, "station_id", labels)
            sums.append(t.assign(evaluation=ev, fold=k, factor=factor, level=level,
                                 feature_set="VV" if n == "cd" else fset, model=n,
                                 variant=vname, selected_detector=sel_det,
                                 selected_model=sel_model))
        m0 = []
        for n in names:
            t = _station_sums(st, y, p0[n]).set_index("station_id").reindex(labels)[SUM_COLS]
            m0.append(t.reset_index().assign(evaluation=ev, fold=k, factor="clean", level=0,
                                             feature_set="VV" if n == "cd" else fset, model=n,
                                             variant="M0", selected_detector=sel_det,
                                             selected_model=sel_model))
        dc = []
        for (lvl, dn, p), c in detc.items():
            t = pd.DataFrame(c, columns=["tp", "fp", "fn", "tn"])
            t.insert(0, "station_id", labels)
            dc.append(t.assign(evaluation=ev, fold=k, severity_level=lvl, detector=dn, pol=p,
                               selected_detector=sel_det))
    unf = pd.DataFrame([{"evaluation": ev, "fold": k, "feature_set": fset, "detector": d_,
                         "values_left_unfilled": n_} for d_, n_ in unfillable.items()])
    return {"unfillable": unf, "sums": pd.concat(sums + m0, ignore_index=True),
            "det": pd.concat(dc, ignore_index=True) if dc else None,
            "rows": pd.concat(rows, ignore_index=True) if rows else None}


def run_detectors(fsets: list[str], n_jobs: int | None = None) -> None:
    """Phase B for the given feature sets; raw outputs per feature set (local)."""
    cfg = load_config()
    n_jobs = cfg["experiment"]["n_jobs"] if n_jobs is None else n_jobs
    rfi.injection_grid()
    splits = evaluation_splits(load_matchups())
    for fset in fsets:
        msel = pd.read_csv(path("processed") / f"stage7_models_selection_{fset}.csv")
        chosen = msel.groupby(["evaluation", "fold"])["selected_family"].first().to_dict()
        t0 = time.time()
        res = Parallel(n_jobs=n_jobs, max_nbytes=None, verbose=5)(
            delayed(_det_task)(ev, k, te, fset, chosen[(ev, k)], fset == "F2", fset == "F2")
            for ev, k, _, te in splits)
        print(f"{fset}: detector grid done in {time.time() - t0:.0f} s", flush=True)
        pd.concat([x["sums"] for x in res], ignore_index=True).to_csv(
            path("processed") / f"stage7_detector_station_sums_{fset}.csv.gz", index=False,
            compression=GZIP)
        pd.concat([x["unfillable"] for x in res], ignore_index=True).to_csv(
            path("processed") / f"stage7_detector_unfillable_{fset}.csv", index=False)
        dets = [x["det"] for x in res if x["det"] is not None]
        if dets:
            pd.concat(dets, ignore_index=True).to_csv(
                path("processed") / "stage7_detector_counts.csv.gz", index=False,
                compression=GZIP)
        pd.concat([x["rows"] for x in res if x["rows"] is not None], ignore_index=True).to_csv(
            path("processed") / f"stage7_rows_detectors_{fset}.csv.gz", index=False,
            compression=GZIP)


# --------------------------------------------------------------------------
# Same-rows correction for discard (added after seeing results, sensitivity
# analysis). In Phase B, M0_kept_<detector> sums M0 over every overpass that
# the detector kept. A kept overpass of a station left with fewer than
# min_obs overpasses has no discard prediction, so M3b and M0_kept were not
# always scored on the same overpasses. This pass repeats the same injections
# and flags (same seeds), finds those overpasses and sums M0 over them, so
# that M0_kept minus this correction covers exactly the overpasses scored for
# M3b. No model is refitted and no Phase B output is changed.
# --------------------------------------------------------------------------

def _kept_correction_task(ev: str, k: int, test: pd.DataFrame, fsets: list[str],
                          sel_models: dict, include_cd: bool) -> pd.DataFrame:
    from threadpoolctl import threadpool_limits

    cfg = load_config()
    grid = rfi.injection_grid(verbose=False)
    sel = pd.read_csv(path("processed") / "stage7_detector_selection.csv")
    choice, sel_det = _choice(sel, ev, k)
    with threadpool_limits(1):
        dets = {(n, p): joblib.load(path("models") / "stage7_detectors" / f"{ev}_fold{k}_{n}_{p}.joblib")
                for n in LEARNED for p in POLS}
        per = {}
        for fset in fsets:
            models = {fam: joblib.load(model_path(ev, fset, fam, k)) for fam in FAMILIES}
            clean = derive(test, fset)
            X0 = clean[features(fset)].to_numpy(float)
            p0 = {fam: predict(m, X0) for fam, m in models.items()}
            p0["selected"] = p0[sel_models[fset]]
            per[fset] = (features(fset), p0)
        cd = (joblib.load(path("models") / "stage2" / f"{ev}_VV_cd_fold{k}.joblib")
              if include_cd else None)
        clean = derive(test, fsets[0])
        y = clean["sm"].to_numpy(float)
        st = clean["station_id"].to_numpy()
        labels = pd.unique(st)
        codes = pd.Series(np.arange(len(labels)), index=labels)[st].to_numpy()
        pos = pd.Series(np.arange(len(clean)), index=clean.index)
        p0_cd = cd.predict(clean) if include_cd else None
        sev_rank = {q: i + 1 for i, q in enumerate(grid["severity_q"])}
        ext_rank = {round(e, 6): i + 1 for i, e in enumerate(grid["extent"])}
        acc = {}

        def add(lv, fs, n, dn, bi, p):
            e = p - y[bi]
            c = codes[bi]
            S = np.column_stack([np.bincount(c, weights=v, minlength=len(labels)) for v in
                                 (np.ones_like(e), e, e * e, np.abs(e), y[bi], y[bi] ** 2,
                                  p, p * p, y[bi] * p)])
            for factor, level in lv.items():
                a = acc.setdefault((factor, level, fs, n, dn), np.zeros((len(labels), len(SUM_COLS))))
                a += S

        for q, rho, pc, pol in product(grid["severity_q"], grid["extent"], grid["p_c"],
                                       grid["polarisation"]):
            lv = {"severity": sev_rank[q], "extent": ext_rank[round(rho, 6)]}
            for s in range(cfg["n_seeds"]):
                g = rng("test_injection", ev, k, q, rho, pc, pol, s)
                obs = rfi.inject(test, grid["sir"][q], rho, pc, pol, g)
                fl = _flags(obs, choice, dets)
                for dn in DETECTORS:
                    kept = rfi.discard(obs, fl[dn])
                    ipos = pos[kept.index].to_numpy()
                    for fset, (cols, p0) in per.items():
                        bad = ~np.isfinite(derive(kept, fset)[cols].to_numpy(float)).all(axis=1)
                        if bad.any():
                            bi = ipos[bad]
                            for n, pv in p0.items():
                                add(lv, fset, n, dn, bi, pv[bi])
                    if include_cd:
                        bad = ~np.isfinite(np.asarray(cd.predict(kept), float))
                        if bad.any():
                            bi = ipos[bad]
                            add(lv, "VV", "cd", dn, bi, p0_cd[bi])
    out = []
    for (factor, level, fs, n, dn), a in acc.items():
        t = pd.DataFrame(a, columns=SUM_COLS)
        t.insert(0, "station_id", labels)
        out.append(t.assign(evaluation=ev, fold=k, factor=factor, level=level, feature_set=fs,
                            model=n, variant=f"M0_kept_{dn}", selected_detector=sel_det))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_kept_correction(fsets: tuple = ("F2", "F3", "F4"), n_jobs: int | None = None) -> None:
    """Writes data/processed/stage7_detector_kept_correction.csv.gz (local)."""
    n_jobs = load_config()["experiment"]["n_jobs"] if n_jobs is None else n_jobs
    rfi.injection_grid()
    splits = evaluation_splits(load_matchups())
    sel_models = {}
    for fset in fsets:
        msel = pd.read_csv(path("processed") / f"stage7_models_selection_{fset}.csv")
        sel_models[fset] = msel.groupby(["evaluation", "fold"])["selected_family"].first().to_dict()
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, max_nbytes=None, verbose=5)(
        delayed(_kept_correction_task)(ev, k, te, list(fsets),
                                       {f: sel_models[f][(ev, k)] for f in fsets}, True)
        for ev, k, _, te in splits)
    print(f"kept-row correction done in {time.time() - t0:.0f} s", flush=True)
    pd.concat(res, ignore_index=True).to_csv(
        path("processed") / "stage7_detector_kept_correction.csv.gz", index=False, compression=GZIP)


def _same_rows_m0(st: pd.DataFrame) -> pd.DataFrame:
    """Adds M0_same_<detector>: M0 on exactly the overpasses scored for
    M3b_<detector> (M0_kept minus the correction). Checks that the overpass
    counts then equal those of M3b for every station, level and model."""
    k = ["evaluation", "fold", "factor", "level", "feature_set", "model", "station_id"]
    cfile = path("processed") / "stage7_detector_kept_correction.csv.gz"
    corr = pd.read_csv(cfile) if cfile.exists() else pd.DataFrame(columns=k + ["variant"] + SUM_COLS)
    parts = []
    for dn in DETECTORS:
        kept = st[st.variant == f"M0_kept_{dn}"].set_index(k)
        c = corr[corr.variant == f"M0_kept_{dn}"].set_index(k)[SUM_COLS]
        same = kept.copy()
        same[SUM_COLS] = kept[SUM_COLS].sub(c.reindex(kept.index).fillna(0.0))
        m3b = st[st.variant == f"M3b_{dn}"].set_index(k)["n"].reindex(same.index).fillna(0.0)
        bad = (same["n"] - m3b).abs() > 1e-6
        assert not bad.any(), f"same-rows check failed for {dn}: {int(bad.sum())} keys"
        parts.append(same.reset_index().assign(variant=f"M0_same_{dn}"))
    return pd.concat([st] + parts, ignore_index=True)


SENS_LABEL = "added after seeing results, sensitivity analysis"


def discard_same_rows(sev: pd.DataFrame) -> pd.DataFrame:
    """Discard error against M0 on exactly the overpasses each detector kept,
    for every detector and every model (h3 primary models marked). Pooled
    over all settings and per severity level, with a station bootstrap; a
    paired per-station comparison with the rolling z-score (unadjusted p).
    Outside the declared H3 test and outside the v2 Holm family."""
    from .stats import _counts as boot_counts, _pct, metrics_from_sums, wilcoxon_one_sided

    rows = []
    for (ev, fs, mdl), g in sev.groupby(["evaluation", "feature_set", "model"]):
        labels = np.sort(g.loc[g.variant == "M0", "station_id"].unique())
        n_lev = g.loc[g.factor == "severity", "level"].nunique()

        def S(variant, level):
            x = g[(g.variant == variant) & (g.factor == "severity")]
            if level is not None:
                x = x[x.level == level]
            return x.groupby("station_id")[SUM_COLS].sum().reindex(labels).fillna(0).to_numpy()

        def st_rmse(T):
            with np.errstate(all="ignore"):
                return np.sqrt(T[:, SUM_COLS.index("e2")] / T[:, SUM_COLS.index("n")])

        for scope, level in [("all settings", None)] + \
                [(f"severity level {l}", l) for l in range(1, n_lev + 1)]:
            c = boot_counts(len(labels), "stage7_same_rows", ev, fs, mdl, scope)
            gap_station = {}
            for dn in DETECTORS + ["selected"]:
                sb, s0 = S(f"M3b_{dn}", level), S(f"M0_same_{dn}", level)
                rb, r0 = metrics_from_sums(sb.sum(0))["rmse"], metrics_from_sums(s0.sum(0))["rmse"]
                gb = metrics_from_sums(c @ sb)["rmse"] - metrics_from_sums(c @ s0)["rmse"]
                lo, hi = _pct(gb[np.isfinite(gb)])
                gap_station[dn] = st_rmse(sb) - st_rmse(s0)
                rows.append({"evaluation": ev, "feature_set": fs, "model": mdl,
                             "model_role": _label(fs, mdl), "scope": scope, "detector": dn,
                             "n_stations": int((sb[:, 0] > 0).sum()),
                             "n_scored": float(sb[:, 0].sum()),
                             "rmse_discard": rb, "rmse_M0_same_rows": r0, "gap": rb - r0,
                             "gap_ci_low": lo, "gap_ci_high": hi, "label": SENS_LABEL})
            # Paired comparison with the rolling z-score: per station,
            # gap(zscore_default) minus gap(detector); positive favours the detector.
            for r in rows[-len(DETECTORS) - 1:]:
                dn = r["detector"]
                if dn == "zscore_default":
                    continue
                d = gap_station["zscore_default"] - gap_station[dn]
                d = d[np.isfinite(d)]
                if len(d) < 5:
                    continue
                w = wilcoxon_one_sided(d, np.zeros(len(d)))
                cc = boot_counts(len(d), "stage7_same_rows_pair", ev, fs, mdl, scope, dn)
                plo, phi = _pct((cc @ d) / len(d))
                r.update({"vs_zscore_mean_diff": float(d.mean()), "vs_zscore_ci_low": plo,
                          "vs_zscore_ci_high": phi, "vs_zscore_median_diff": float(np.median(d)),
                          "vs_zscore_n_stations": len(d), "vs_zscore_z": w["z"],
                          "vs_zscore_p_unadjusted": w["p"]})
    out = pd.DataFrame(rows)
    out["note"] = ("not part of the declared H3 test and not in the v2 Holm family; "
                   "vs_zscore difference = gap(rolling z-score) minus gap(detector), "
                   "positive favours the detector")
    return out


# --------------------------------------------------------------------------
# Aggregation, H3 test and the v2 Holm family
# --------------------------------------------------------------------------

def _label(fs: str, model: str) -> str:
    h3 = load_config()["v2_study"]["h3"]
    if model in h3["not_informative_for_recovery"]:
        return "not informative for recovery"
    return "primary" if model in h3["primary_models"].get(fs, []) else "other"


def _fold_selected_detector() -> dict:
    """(evaluation, fold) -> detector chosen by inner F1 on training stations."""
    sel = pd.read_csv(path("processed") / "stage7_detector_selection.csv")
    return sel.groupby(["evaluation", "fold"])["selected_detector"].first().to_dict()


def _add_selected_sums(st: pd.DataFrame) -> pd.DataFrame:
    """Add the "selected" detector variants. In each outer fold they are the
    variants of the detector chosen in that fold, copied row for row."""
    parts = []
    for dn in DETECTORS:
        for pre in ("M3_", "M3b_", "M0_kept_", "M0_same_"):
            x = st[(st.variant == f"{pre}{dn}") & (st.selected_detector == dn)]
            parts.append(x.assign(variant=f"{pre}selected"))
    return pd.concat([st] + parts, ignore_index=True)


def _add_selected_counts(dc: pd.DataFrame) -> pd.DataFrame:
    x = dc[dc.detector == dc.selected_detector].assign(detector="selected")
    return pd.concat([dc, x], ignore_index=True)


def aggregate_detectors() -> dict[str, pd.DataFrame]:
    """Recovery, detection and selection tables; H3 test; v2 Holm family."""
    from .stats import _counts as boot_counts, _pct, metrics_from_sums

    fsets = [f for f in ("F2", "F3", "F4")
             if (path("processed") / f"stage7_detector_station_sums_{f}.csv.gz").exists()]
    st = pd.concat([pd.read_csv(path("processed") / f"stage7_detector_station_sums_{f}.csv.gz")
                    for f in fsets], ignore_index=True)
    st = _add_selected_sums(_same_rows_m0(st))
    n_runs = load_config()["n_seeds"] * len(rfi.injection_grid(verbose=False)["p_c"]) * \
        len(rfi.injection_grid(verbose=False)["polarisation"])
    sev = st[st.factor.isin(["severity", "clean"])]
    rec, by_level = [], []
    for (ev, fs, mdl), g in sev.groupby(["evaluation", "feature_set", "model"]):
        labels = np.sort(g.loc[g.variant == "M0", "station_id"].unique())

        def S(variant, level=None):
            x = g[g.variant == variant]
            if level is not None:
                x = x[x.level == level]
            return x.groupby("station_id")[SUM_COLS].sum().reindex(labels).fillna(0).to_numpy()

        S0 = S("M0")
        variants = sorted(v for v in g.variant.unique() if v.startswith(("M3_", "M3b_")))
        n_lev = g.loc[g.factor == "severity", "level"].nunique()
        for scope, level, reps in [("all settings", None, n_runs * 25)] + \
                [(f"severity level {l}", l, n_runs * 5) for l in range(1, n_lev + 1)]:
            c = boot_counts(len(labels), "stage7_det", ev, fs, mdl, scope)
            s0 = S0 * reps
            r0 = (metrics_from_sums(s0.sum(0))["rmse"], metrics_from_sums(c @ s0)["rmse"])
            s1 = S("M1", level)
            r1 = (metrics_from_sums(s1.sum(0))["rmse"], metrics_from_sums(c @ s1)["rmse"])
            d = (r1[0] - r0[0], r1[1] - r0[1])
            dlo, dhi = _pct(d[1])
            base = {"evaluation": ev, "feature_set": fs, "model": mdl, "scope": scope,
                    "model_role": _label(fs, mdl), "n_stations": len(labels),
                    "rmse_M0": r0[0], "rmse_M1": r1[0], "D": d[0], "D_ci_low": dlo,
                    "D_ci_high": dhi, "D_significant": bool(dlo > 0)}
            out = rec if level is None else by_level
            for v in variants:
                sv = S(v, level)
                rv = (metrics_from_sums(sv.sum(0))["rmse"], metrics_from_sums(c @ sv)["rmse"])
                gpt, gb = r1[0] - rv[0], r1[1] - rv[1]
                glo, ghi = _pct(gb)
                with np.errstate(all="ignore"):
                    rr_b = np.where(d[1] > 1e-12, gb / d[1], np.nan)
                rlo, rhi = _pct(rr_b[np.isfinite(rr_b)]) if np.isfinite(rr_b).any() else (np.nan, np.nan)
                method, det = ("discard", v[4:]) if v.startswith("M3b_") else ("fill", v[3:])
                row = {**base, "method": method, "detector": det, "rmse_variant": rv[0],
                       "G": gpt, "G_ci_low": glo, "G_ci_high": ghi,
                       "share_recovered": gpt / d[0] if d[0] > 0 else np.nan,
                       "share_ci_low": rlo, "share_ci_high": rhi,
                       "flag": "" if base["D_significant"] else "D not significant"}
                if method == "discard":
                    sk = S(f"M0_same_{det}", level)
                    rk = (metrics_from_sums(sk.sum(0))["rmse"], metrics_from_sums(c @ sk)["rmse"])
                    gap_b = rv[1] - rk[1]
                    row["rmse_M0_same_rows"] = rk[0]
                    row["gap_to_M0_same_rows"] = rv[0] - rk[0]
                    row["gap_ci_low"], row["gap_ci_high"] = _pct(gap_b)
                out.append(row)
    rec, by_level = pd.DataFrame(rec), pd.DataFrame(by_level)

    # Detection metrics per severity level (counts recorded once per split).
    dc = _add_selected_counts(pd.read_csv(path("processed") / "stage7_detector_counts.csv.gz"))
    det_rows = []
    for (ev, lvl, dn), g in dc.groupby(["evaluation", "severity_level", "detector"]):
        t = g.groupby("station_id")[["tp", "fp", "fn", "tn"]].sum()
        S_ = t.to_numpy()
        c = boot_counts(len(t), "stage7_detrate", ev, lvl, dn)

        def m(T):
            tp, fp, fn, tn = (T[..., i] for i in range(4))
            with np.errstate(all="ignore"):
                return {"precision": tp / (tp + fp), "recall": tp / (tp + fn),
                        "false_alarm_rate": fp / (fp + tn), "f1": 2 * tp / (2 * tp + fp + fn)}
        pt, bt = m(S_.sum(0)), m(c @ S_)
        for q in pt:
            lo, hi = _pct(bt[q][np.isfinite(bt[q])])
            det_rows.append({"evaluation": ev, "severity_level": lvl, "detector": dn,
                             "quantity": q, "estimate": float(pt[q]), "ci_low": lo, "ci_high": hi,
                             "n_stations": len(t), "note": "both polarisations pooled"})
    detection = pd.DataFrame(det_rows)
    sel = pd.read_csv(path("processed") / "stage7_detector_selection.csv")
    chosen = (sel.groupby(["evaluation", "fold"])["selected_detector"].first().reset_index())
    h3, family = h3_test(sev)
    out = {"stage7_detector_recovery": rec, "stage7_detector_recovery_by_severity": by_level,
           "stage7_detector_detection": detection, "stage7_detector_selection": sel,
           "stage7_detector_chosen": chosen, "stage7_detector_h3": h3,
           "stage7_v2_family": family,
           "stage7_detector_discard_same_rows": discard_same_rows(sev)}
    for name, t in out.items():
        t.to_csv(path("results_aggregate") / f"{name}.csv", index=False)
    return out


def h3_test(sev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H3: per station, G(selected) minus G(zscore_default), pooled over the grid."""
    from statsmodels.stats.multitest import multipletests

    from .stats import _counts as boot_counts, _pct, wilcoxon_one_sided

    h3 = load_config()["v2_study"]["h3"]
    ev = h3["test"]["evaluation"]
    rows = []
    g_ev = sev[sev.evaluation == ev]
    for fs, models in h3["primary_models"].items():
        for mdl in models:
            g = g_ev[(g_ev.feature_set == fs) & (g_ev.model == mdl)]
            if g.empty:
                continue
            pooled = g.groupby(["station_id", "variant"])[["e2", "n"]].sum()
            rmse = np.sqrt(pooled["e2"] / pooled["n"]).unstack("variant")
            for method, pre in (("fill", "M3_"), ("discard", "M3b_")):
                g_sel = rmse["M1"] - rmse[f"{pre}selected"]
                g_base = rmse["M1"] - rmse[f"{pre}zscore_default"]
                diff = (g_sel - g_base).dropna()
                w = wilcoxon_one_sided(diff.to_numpy(), np.zeros(len(diff)))
                c = boot_counts(len(diff), "stage7_h3", fs, mdl, method)
                lo, hi = _pct((c @ diff.to_numpy()) / len(diff))
                rows.append({"hypothesis": "H3", "evaluation": ev, "feature_set": fs,
                             "model": mdl, "method": method, "n_stations": len(diff),
                             "mean_diff_G": float(diff.mean()), "ci_low": lo, "ci_high": hi,
                             "median_diff_G": float(diff.median()), "z": w["z"], "r": w["r"],
                             "p": w["p"]})
    h3t = pd.DataFrame(rows)
    # v2 Holm family so far: H1 (primary) and H3 tests.
    h1 = pd.read_csv(path("results_aggregate") / "stage7_models_h1.csv")
    h1 = h1[h1.primary].assign(hypothesis="H1", test=lambda d: d.factor)
    fam = pd.concat([h1[["hypothesis", "evaluation", "feature_set", "model", "test", "p"]],
                     h3t.assign(test=h3t.method)[["hypothesis", "evaluation", "feature_set",
                                                    "model", "test", "p"]]], ignore_index=True)
    ok = fam["p"].notna()
    fam["p_holm"] = np.nan
    fam.loc[ok, "p_holm"] = multipletests(fam.loc[ok, "p"], method="holm")[1]
    fam["note"] = "v2 Holm family (H1 and H3 tests so far)"
    h3t = h3t.merge(fam[fam.hypothesis == "H3"][["feature_set", "model", "test", "p_holm"]]
                    .rename(columns={"test": "method"}), on=["feature_set", "model", "method"])
    return h3t, fam


def merge_detector_rows() -> str:
    """Merge the per-feature-set row files into stage7_rows_detectors.csv.gz."""
    keys = ["evaluation", "fold", "station_id", "t", "scenario", "seed"]
    merged = None
    for f in ("F2", "F3", "F4"):
        p = path("processed") / f"stage7_rows_detectors_{f}.csv.gz"
        if not p.exists():
            continue
        r = pd.read_csv(p)
        if merged is None:
            merged = r
            continue
        new = [c for c in r.columns if c.count("|") == 2 and c not in merged.columns]
        assert len(r) == len(merged)
        merged = merged.merge(r[keys + new], on=keys)
    # "selected" detector columns: per row, the chosen detector of its fold.
    chosen = _fold_selected_detector()
    det = np.array([chosen[(e, k)] for e, k in zip(merged["evaluation"], merged["fold"])])
    pairs = sorted({tuple(c.split("|")[:2]) for c in merged.columns if c.count("|") == 2})
    new_cols = {}
    for fs, mdl in pairs:
        for pre in ("M3_", "M3b_"):
            v = np.full(len(merged), np.nan, dtype="float32")
            for dn in DETECTORS:
                m = det == dn
                if m.any():
                    v[m] = merged[f"{fs}|{mdl}|{pre}{dn}"].to_numpy()[m]
            new_cols[f"{fs}|{mdl}|{pre}selected"] = v
    merged = pd.concat([merged, pd.DataFrame(new_cols, index=merged.index)], axis=1)
    out = path("processed") / "stage7_rows_detectors.csv.gz"
    merged.to_csv(out, index=False, compression=GZIP)
    return str(out)


FLIP_VARIANTS = ["M1"] + [f"M3_{d}" for d in DETECTORS + ["selected"]] + \
    [f"M3b_{d}" for d in DETECTORS + ["selected"]]
