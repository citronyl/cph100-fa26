"""EEG band-power ridge models. Features: log band power (delta, theta, alpha, beta, gamma) per channel
in a window of the cached segments, computed once per (window, normalization) and cached.

For each window and each normalization option in config.NORMS two ridge models are fit, out of fold like
the baselines, with the ridge strength chosen by children-disjoint inner CV:
    eeg_<window>_<norm>      EEG features only
    histeeg_<window>_<norm>  the `history` design plus the EEG features
`history` itself is added to the file so `evaluate` can score history+EEG against history alone.
The 'pre' window is fit and scored on press-free trials only; 'challenge' uses every usable trial.
"""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

from . import baselines, config, data_utils, windows

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ALPHAS = np.logspace(1, 6, 11)
CHUNK = 1000
_G = {}                      # shared with forked workers


def _samples(window):
    lo, hi = {**config.WINDOWS, **config.EXTRA_WINDOWS}[window]
    return (int(round((lo - config.SEG_S[0]) * config.SFREQ)), int(round((hi - config.SEG_S[0]) * config.SFREQ)))


def _chunk(job):
    a, b = job
    g = _G
    X = np.memmap(g["seg"], dtype=np.float16, mode="r", shape=(g["n"], config.N_CH, config.N_SAMPLES))
    z = windows.normalize(np.asarray(X[a:b], dtype=np.float32), g["run_ix"][a:b], g["norm"], g["tr"], g["S"],
                          g["bad"], "mean", g["ptp"][a:b])
    lo, hi = g["samples"]
    seg = z[:, :, lo:hi]
    seg = (seg - seg.mean(2, keepdims=True)) * np.hanning(hi - lo)
    P = np.abs(np.fft.rfft(seg, axis=2)) ** 2
    f = np.fft.rfftfreq(hi - lo, 1 / config.SFREQ)
    out = np.stack([P[:, :, (f >= l) & (f < h)].mean(2) for l, h in BANDS.values()], axis=2)
    return a, np.log10(out + 1e-10).reshape(b - a, -1).astype(np.float32)


def band_features(window, norm, I, V_dev_rows):
    """(index rows, channels x bands) log band power, cached. For norm 'train' the channel statistics come
    from the cross-validation children only (never the test release); they use no labels, and a per-channel
    scale only shifts log power by a constant that the ridge's standardization removes."""
    seg_path, _, _ = windows._paths()
    cache = seg_path.with_name(f"bandpower_{window}_{norm}.npy")
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    X, _, S = windows.load_segments()
    _G.update(seg=seg_path, n=len(I), run_ix=I["run_ix"].to_numpy(), norm=norm, S=S, bad=windows.bad_channels(S),
              ptp=windows.trial_ptp(), samples=_samples(window),
              tr=windows.train_stats(X, V_dev_rows) if norm == "train" else None)
    out = np.zeros((len(I), config.N_CH * len(BANDS)), np.float32)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(8) as pool:
        futs = [pool.submit(_chunk, (a, min(a + CHUNK, len(I)))) for a in range(0, len(I), CHUNK)]
        for f in tqdm(as_completed(futs), total=len(futs), desc=f"band power {window} {norm}"):
            a, F = f.result()
            out[a:a + len(F)] = F
    np.save(cache, out)
    return out


# ----------------------------------------------------------------------------- ridge

def _std(X):
    m, s = X.mean(0), X.std(0)
    s[s < 1e-8] = 1.0
    return m, s


def _eig(Z, yc):
    w, V = np.linalg.eigh((Z.T @ Z).astype(np.float64))
    return w, V, V.T @ (Z.T @ yc).astype(np.float64)


def fit_ridge(X, y, groups, alphas=None):
    """Ridge on standardized features; the strength is the grid value with the lowest error under
    leave-one-group-out CV over `groups` (children-disjoint folds). Returns a predict function and the strength."""
    alphas = ALPHAS if alphas is None else alphas
    sse = np.zeros(len(alphas))
    for g in np.unique(groups):
        tr, va = groups != g, groups == g
        m, s = _std(X[tr]); Z = (X[tr] - m) / s; ym = y[tr].mean()
        w, V, Vb = _eig(Z, y[tr] - ym)
        Zv = (X[va] - m) / s
        for i, a in enumerate(alphas):
            sse[i] += ((y[va] - (Zv @ (V @ (Vb / (w + a))) + ym)) ** 2).sum()
    alpha = alphas[int(np.argmin(sse))]
    m, s = _std(X); Z = (X - m) / s; ym = y.mean()
    w, V, Vb = _eig(Z, y - ym)
    coef = V @ (Vb / (w + alpha))
    return (lambda Xn: ((Xn - m) / s) @ coef + ym), alpha


def run_ridge(T, S):
    V = baselines.trial_table(T, S)
    seg_path, idx_path, _ = windows._paths()
    I = pd.read_csv(idx_path)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(I[keys + ["row"]], on=keys, how="left", validate="one_to_one")
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    if V[["row", "keep_pre", "keep_eeg"]].isna().any().any():
        raise ValueError("some trials have no segment or flags; rerun main.py windows and windows --cut")
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    H_all = baselines._x_history(V, V.loc[V["split"] == "cv", "y"].mean())[:, 1:].astype(np.float32)
    y = V["y"].to_numpy(float)
    P = V[data_utils.PRED_KEYS].copy()
    for window in ("pre", "challenge"):
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window == "pre" else V["keep_eeg"].to_numpy()
        for norm in config.NORMS:
            F = np.asarray(band_features(window, norm, I, dev_rows))[V["row"].to_numpy()]
            for name, X in ((f"eeg_{window}_{norm}", F), (f"histeeg_{window}_{norm}", np.hstack([H_all, F]))):
                pred = np.full(len(V), np.nan)
                dev = ((V["split"] == "cv") & use).to_numpy()
                folds = V["fold"].to_numpy()
                alphas = []
                for k in sorted(V.loc[V["split"] == "cv", "fold"].unique()):
                    tr, te = dev & (folds != k), dev & (folds == k)
                    f, a = fit_ridge(X[tr], y[tr], folds[tr])
                    pred[te] = f(X[te]); alphas.append(a)
                te = ((V["split"] == "test") & use).to_numpy()
                f, a = fit_ridge(X[dev], y[dev], folds[dev])
                pred[te] = f(X[te]); alphas.append(a)
                P[name] = pred
                print(f"{name}: ridge strengths per fold and test {[f'{a:.0e}' for a in alphas]}")
    hist = data_utils.load_preds("baselines")[keys + ["history"]]
    return P.merge(hist, on=keys, how="left", validate="one_to_one")


def hist_control(T, S):
    """History-only ridge, same pipeline as the history+EEG ridge (standardized features, ridge strength by
    children-disjoint CV), per window's trial set. The unpenalized `history` baseline differs from
    histeeg_* in the penalty as well as in the EEG features; this control isolates what the EEG adds."""
    V = baselines.trial_table(T, S)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    H = baselines._x_history(V, V.loc[V["split"] == "cv", "y"].mean())[:, 1:].astype(np.float32)
    y, folds = V["y"].to_numpy(float), V["fold"].to_numpy()
    out = V[keys].copy()
    for window in ("pre", "challenge"):
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window == "pre" else V["keep_eeg"].to_numpy()
        pred = np.full(len(V), np.nan)
        dev = ((V["split"] == "cv") & use).to_numpy()
        for k in sorted(V.loc[V["split"] == "cv", "fold"].unique()):
            tr, te = dev & (folds != k), dev & (folds == k)
            pred[te] = fit_ridge(H[tr], y[tr], folds[tr])[0](H[te])
        te = ((V["split"] == "test") & use).to_numpy()
        pred[te] = fit_ridge(H[dev], y[dev], folds[dev])[0](H[te])
        out[f"hist_{window}"] = pred
    return out


def _auc(score, label):
    r = pd.Series(score).rank().to_numpy()
    n1 = int(label.sum()); n0 = len(label) - n1
    return (r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def side_decoding(T, S, n_boot=200):
    """Controls for the pipeline: decode which side the target (and, on correct trials, the press) was on from
    the band-power features, out of fold. The pre-target window must stay at chance (AUC 0.5): the side is
    random and unknown before the target, so anything above chance would be leakage. The challenge window
    should be well above chance: lateralized motor and visual activity, which also checks that the event
    clock and the EEG clock line up."""
    V = baselines.trial_table(T, S)
    seg_path, idx_path, _ = windows._paths()
    I = pd.read_csv(idx_path)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(I[keys + ["row"]], on=keys, how="left", validate="one_to_one")
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    lab = V["side"].astype(str).str.lower().str.contains("left").to_numpy().astype(float)
    folds, split, pid = V["fold"].to_numpy(), V["split"].to_numpy(), V["pid"].to_numpy()
    rng = np.random.default_rng(config.SEED)
    for window in ("pre", "challenge"):
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window == "pre" else V["keep_eeg"].to_numpy()
        for norm in config.NORMS:
            F = np.asarray(band_features(window, norm, I, dev_rows))[V["row"].to_numpy()]
            pred = np.full(len(V), np.nan)
            dev = (split == "cv") & use
            for k in sorted(set(folds[split == "cv"])):
                tr, te = dev & (folds != k), dev & (folds == k)
                pred[te] = fit_ridge(F[tr], 2 * lab[tr] - 1, folds[tr])[0](F[te])
            te = (split == "test") & use
            pred[te] = fit_ridge(F[dev], 2 * lab[dev] - 1, folds[dev])[0](F[te])
            for name, msk in (("cv", dev), ("test", te)):
                sc, y, p = pred[msk], lab[msk], pid[msk]
                kids = np.unique(p); ix = {c: np.where(p == c)[0] for c in kids}
                boots = []
                for _ in range(n_boot):
                    pick = np.concatenate([ix[c] for c in rng.choice(kids, len(kids))])
                    boots.append(_auc(sc[pick], y[pick]))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                print(f"side decoding, {window} window, {norm}, {name}: AUC {_auc(sc, y):.3f} [{lo:.3f}, {hi:.3f}] "
                      f"({int(msk.sum())} trials; 0.5 is chance)")


# --------------------------------------------------------------------- gradient boosting

def gbm_fit_predict(X, y, tr, va, te, max_iter=300, seed=0):
    """Histogram gradient boosting fit on rows `tr`; the number of trees is the one with the lowest error on
    rows `va` (different children), and predictions for rows `te` use that many trees. No other tuning."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                      l2_regularization=1.0, early_stopping=False, random_state=seed)
    m.fit(X[tr], y[tr])
    errs = [((y[va] - p) ** 2).mean() for p in m.staged_predict(X[va])]
    best = int(np.argmin(errs))
    for i, p in enumerate(m.staged_predict(X[te])):
        if i == best:
            return p, best + 1, errs[best]


def run_gbm(T, S, norm="run", seed=0, max_iter=300):
    """Gradient boosting on the band-power features (and the history features), out of fold like the ridge:
        gbm_hist_<window>     history features only (the matched control)
        gbm_eeg_<window>      EEG features only
        gbm_histeeg_<window>  history plus EEG features
    The pre window is fit and scored on press-free trials only, the challenge window on every usable trial.
    Run with OMP_NUM_THREADS=6 to leave CPU for a CNN training at the same time."""
    V = baselines.trial_table(T, S)
    seg_path, idx_path, _ = windows._paths()
    I = pd.read_csv(idx_path)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(I[keys + ["row"]], on=keys, how="left", validate="one_to_one")
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    H_all = baselines._x_history(V, V.loc[V["split"] == "cv", "y"].mean())[:, 1:].astype(np.float32)
    y = V["y"].to_numpy(float)
    folds, split = V["fold"].to_numpy(), V["split"].to_numpy()
    P = V[data_utils.PRED_KEYS].copy()
    for window in ("pre", "challenge"):
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window == "pre" else V["keep_eeg"].to_numpy()
        F = np.asarray(band_features(window, norm, I, dev_rows))[V["row"].to_numpy()]
        for name, X in ((f"gbm_hist_{window}", H_all), (f"gbm_eeg_{window}", F),
                        (f"gbm_histeeg_{window}", np.hstack([H_all, F]))):
            pred = np.full(len(V), np.nan)
            jobs = [(k, (split == "cv") & use & (folds != k), (split == "cv") & use & (folds == k))
                    for k in sorted(set(folds[split == "cv"]))]
            jobs.append((-1, (split == "cv") & use, (split == "test") & use))
            for k, trn, tst in tqdm(jobs, desc=name):
                fs = sorted(set(folds[trn]))
                val_fold = fs[fs.index(k + 1)] if (k + 1) in fs else fs[0]
                tr, va = np.where(trn & (folds != val_fold))[0], np.where(trn & (folds == val_fold))[0]
                te = np.where(tst)[0]
                pred[te], n_trees, err = gbm_fit_predict(X, y, tr, va, te, max_iter, seed)
                tqdm.write(f"  fold {k}: {n_trees} trees of {max_iter}, validation MSE {err:.4f}")
            P[name] = pred
    hist = data_utils.load_preds("baselines")[keys + ["history"]]
    return P.merge(hist, on=keys, how="left", validate="one_to_one")


# ------------------------------------------------- sliding windows, joint model, miss label
# Fixed in advance (config.SLIDE): 0.5 s windows every 0.25 s across the pre period, on the same press-free
# trials as the 'pre' window, so the matched controls (hist_pre, gbm_hist_pre) apply unchanged. Band power per
# window is computed in one pass and cached.

def _band_power(seg):
    n = seg.shape[2]
    seg = (seg - seg.mean(2, keepdims=True)) * np.hanning(n)
    P = np.abs(np.fft.rfft(seg, axis=2)) ** 2
    f = np.fft.rfftfreq(n, 1 / config.SFREQ)
    out = np.stack([P[:, :, (f >= l) & (f < h)].mean(2) for l, h in BANDS.values()], axis=2)
    return np.log10(out + 1e-10).reshape(len(seg), -1).astype(np.float32)


def _chunk_slide(job):
    a, b = job
    g = _G
    X = np.memmap(g["seg"], dtype=np.float16, mode="r", shape=(g["n"], config.N_CH, config.N_SAMPLES))
    z = windows.normalize(np.asarray(X[a:b], dtype=np.float32), g["run_ix"][a:b], g["norm"], g["tr"], g["S"],
                          g["bad"], "mean", g["ptp"][a:b])
    w = g["wlen"]
    return a, np.stack([_band_power(z[:, :, s:s + w]) for s in g["starts"]], axis=1)


def slide_features(norm, I, V_dev_rows):
    """(index rows, windows, channels x bands) log band power of every sliding window, cached."""
    seg_path, _, _ = windows._paths()
    cache = seg_path.with_name(f"bandpower_slide_{norm}.npy")
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    X, _, S = windows.load_segments()
    starts = [int(round((lo - config.SEG_S[0]) * config.SFREQ)) for lo, _ in config.SLIDE]
    _G.update(seg=seg_path, n=len(I), run_ix=I["run_ix"].to_numpy(), norm=norm, S=S, bad=windows.bad_channels(S),
              ptp=windows.trial_ptp(), starts=starts, wlen=int(round(config.SLIDE_S * config.SFREQ)),
              tr=windows.train_stats(X, V_dev_rows) if norm == "train" else None)
    out = np.zeros((len(I), len(starts), config.N_CH * len(BANDS)), np.float32)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(8) as pool:
        futs = [pool.submit(_chunk_slide, (a, min(a + CHUNK, len(I)))) for a in range(0, len(I), CHUNK)]
        for f in tqdm(as_completed(futs), total=len(futs), desc=f"sliding band power {norm}"):
            a, F = f.result()
            out[a:a + len(F)] = F
    tmp = cache.with_name(f"bandpower_slide_{norm}_tmp.npy")
    np.save(tmp, out)
    tmp.rename(cache)
    return out


def _with_eeg(V):
    """Add each trial's row in the segment file and the keep_pre / keep_eeg flags."""
    _, idx_path, _ = windows._paths()
    I = pd.read_csv(idx_path)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(I[keys + ["row"]], on=keys, how="left", validate="one_to_one")
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    if V[["row", "keep_pre", "keep_eeg"]].isna().any().any():
        raise ValueError("some trials have no segment or flags; rerun main.py windows and windows --cut")
    return V, I


def _prep_rt(T, S):
    V, I = _with_eeg(baselines.trial_table(T, S))
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    H = baselines._x_history(V, V.loc[V["split"] == "cv", "y"].mean())[:, 1:].astype(np.float32)
    return V, I, dev_rows, H


def _oof(V, use, fn, desc=None):
    """Out-of-fold predictions like the other models: each CV fold from the other folds, the test release from
    all CV children. fn(train_mask, test_mask) returns the predictions for the test rows."""
    folds, split = V["fold"].to_numpy(), V["split"].to_numpy()
    dev = (split == "cv") & use
    jobs = [(dev & (folds != k), dev & (folds == k)) for k in sorted(set(folds[split == "cv"]))]
    jobs.append((dev, (split == "test") & use))
    pred = np.full(len(V), np.nan)
    for tr, te in tqdm(jobs, desc=desc):
        pred[te] = fn(tr, te)
    return pred


def _ridge_oof(V, use, X, y, desc, alphas=None):
    folds = V["fold"].to_numpy()
    chosen = []

    def fn(tr, te):
        f, a = fit_ridge(X[tr], y[tr], folds[tr], alphas)
        chosen.append(a)
        return f(X[te])
    pred = _oof(V, use, fn, desc)
    grid = ALPHAS if alphas is None else alphas
    edge = sum(a in (grid[0], grid[-1]) for a in chosen)
    print(f"{desc}: ridge strengths {[f'{a:.0e}' for a in chosen]}" + (f"  ({edge} at the edge of the grid)" if edge else ""))
    return pred


def _gbm_oof(V, use, X, y, desc, seed=0, max_iter=300):
    folds = V["fold"].to_numpy()

    def fn(tr, te):
        vf = sorted(set(folds[tr]))[0]                       # trees are counted on one held-out fold of other children
        trn, va = np.where(tr & (folds != vf))[0], np.where(tr & (folds == vf))[0]
        p, n_trees, err = gbm_fit_predict(X, y, trn, va, np.where(te)[0], max_iter, seed)
        tqdm.write(f"    {n_trees} trees of {max_iter}, validation MSE {err:.4f}")
        return p
    return _oof(V, use, fn, desc)


def run_slide(T, S, norm="run"):
    """Ridge on each sliding window, EEG only (eeg_s<i>) and with the history features (histeeg_s<i>), plus one
    joint model on all windows together (eeg_joint, histeeg_joint) so the change in power over the pre period is
    visible to the model. Matched control: hist_pre in preds_ridge."""
    V, I, dev_rows, H = _prep_rt(T, S)
    y = V["y"].to_numpy(float)
    use = (V["keep_eeg"] & V["keep_pre"]).to_numpy()
    F = np.asarray(slide_features(norm, I, dev_rows))[V["row"].to_numpy()]      # trials, windows, features
    P = V[data_utils.PRED_KEYS].copy()
    for i, (lo, hi) in enumerate(config.SLIDE):
        print(f"window s{i}: {lo:+.2f} to {hi:+.2f} s")
        P[f"eeg_s{i}"] = _ridge_oof(V, use, F[:, i], y, f"eeg_s{i}")
        P[f"histeeg_s{i}"] = _ridge_oof(V, use, np.hstack([H, F[:, i]]), y, f"histeeg_s{i}")
    J = F.reshape(len(F), -1)
    wide = np.logspace(2, 7, 11)                              # many more features, so a stronger penalty is allowed
    P["eeg_joint"] = _ridge_oof(V, use, J, y, "eeg_joint", wide)
    P["histeeg_joint"] = _ridge_oof(V, use, np.hstack([H, J]), y, "histeeg_joint", wide)
    return P


def run_slide_gbm(T, S, norm="run", seed=0):
    """Gradient boosting on the non-overlapping windows s0, s2, s4, s6 (gbm_eeg_s<i>, gbm_histeeg_s<i>) and on
    those four plus the last-minus-first change in power (gbm_eeg_jointd, gbm_histeeg_jointd). Same settings as
    gbm_hist_pre, the matched control in preds_gbm."""
    V, I, dev_rows, H = _prep_rt(T, S)
    y = V["y"].to_numpy(float)
    use = (V["keep_eeg"] & V["keep_pre"]).to_numpy()
    F = np.asarray(slide_features(norm, I, dev_rows))[V["row"].to_numpy()]
    P = V[data_utils.PRED_KEYS].copy()
    for i in (0, 2, 4, 6):
        lo, hi = config.SLIDE[i]
        print(f"window s{i}: {lo:+.2f} to {hi:+.2f} s")
        P[f"gbm_eeg_s{i}"] = _gbm_oof(V, use, F[:, i], y, f"gbm_eeg_s{i}", seed)
        P[f"gbm_histeeg_s{i}"] = _gbm_oof(V, use, np.hstack([H, F[:, i]]), y, f"gbm_histeeg_s{i}", seed)
    J = np.hstack([F[:, 0], F[:, 2], F[:, 4], F[:, 6], F[:, 6] - F[:, 0]])
    P["gbm_eeg_jointd"] = _gbm_oof(V, use, J, y, "gbm_eeg_jointd", seed)
    P["gbm_histeeg_jointd"] = _gbm_oof(V, use, np.hstack([H, J]), y, "gbm_histeeg_jointd", seed)
    return P


def miss_table(T, S):
    """Cohort trials that are either a miss (no press in the 2.4 s window) or have a valid RT; y = 1 for a miss.
    Presses with an RT outside the valid range are left out. Also returns the fill for missing history."""
    C = T[T["in_cohort"]].sort_values(["pid", "run", "trial_n"]).reset_index(drop=True)
    C = C.join(baselines.history_features(C))
    V = C[(C["n_press"] == 0) | C["rt_valid"]].copy()
    V["y"] = (V["n_press"] == 0).astype(float)
    missing = set(V["pid"]) - set(S["pid"])
    if missing:
        raise ValueError(f"{len(missing)} cohort children are not in splits.csv; rerun 'python main.py splits'")
    V = V.merge(S[["pid", "split", "fold"]], on="pid").reset_index(drop=True)
    return V, float(np.log(C.loc[C["rt_valid"], "rt"]).mean())


def run_miss(T, S, norm="run", seed=0):
    """The same models with the label 'no response within the window' (0/1, squared error) instead of log RT.
    Columns per window: mhist_<w> (history only ridge, the matched control), meeg_<w>, mhisteeg_<w> (ridge) and
    gmhist_<w>, gmeeg_<w>, gmhisteeg_<w> (boosting). The pre window is the question; the challenge window, which
    contains the press, is the control. Score with: evaluate miss --keep pre eeg --vs mhist_pre"""
    V, fill = miss_table(T, S)
    V, I = _with_eeg(V)
    V["ceiling"] = baselines.trait_ceiling(V)                  # the child's miss rate in their other runs
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    H = baselines._x_history(V, fill)[:, 1:].astype(np.float32)
    y = V["y"].to_numpy(float)
    P = V[data_utils.PRED_KEYS + ["ceiling"]].copy()
    P["global"] = _oof(V, V["keep_eeg"].to_numpy(), lambda tr, te: np.full(int(te.sum()), y[tr].mean()), "global")
    for window in ("pre", "challenge"):
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window == "pre" else V["keep_eeg"].to_numpy()
        F = np.asarray(band_features(window, norm, I, dev_rows))[V["row"].to_numpy()]
        for name, X in (("mhist", H), ("meeg", F), ("mhisteeg", np.hstack([H, F]))):
            P[f"{name}_{window}"] = _ridge_oof(V, use, X, y, f"{name}_{window}")
            P[f"g{name}_{window}"] = _gbm_oof(V, use, X, y, f"g{name}_{window}", seed)
    return P


# ------------------------------------------------------------------------------- CNN
# A compact EEGNet-style network (temporal conv, depthwise spatial conv over channels, separable conv) on the
# normalized window, regressing standardized log RT. torch is imported inside the functions so the cheap
# models above need none. One seed per call of run_cnn; the seeds are saved as preds_cnn_s<seed>.csv so the
# spread between seeds is visible. Inputs are clipped to +-CLIP_Z after normalizing.
CLIP_Z = 20.0


def _chunk_win(job):
    a, b = job
    g = _G
    X = np.memmap(g["seg"], dtype=np.float16, mode="r", shape=(g["n"], config.N_CH, config.N_SAMPLES))
    z = windows.normalize(np.asarray(X[a:b], dtype=np.float32), g["run_ix"][a:b], g["norm"], g["tr"], g["S"],
                          g["bad"], "mean", g["ptp"][a:b])
    lo, hi = g["samples"]
    out = np.memmap(g["out"], dtype=np.float16, mode="r+", shape=(g["n"], config.N_CH, hi - lo))
    out[a:b] = np.clip(z[:, :, lo:hi], -CLIP_Z, CLIP_Z).astype(np.float16)    # written here, not sent back
    out.flush()
    return b - a


def window_arrays(window, norm, I, dev_rows):
    """(index rows, channels, samples) normalized window as float16, cached (about 6 GB per window and
    normalization). Same normalization options and channel masking as the band-power features."""
    seg_path, _, _ = windows._paths()
    lo, hi = _samples(window)
    cache = seg_path.with_name(f"windowed_{window}_{norm}.f16")
    if cache.exists():
        return np.memmap(cache, dtype=np.float16, mode="r", shape=(len(I), config.N_CH, hi - lo))
    X, _, S = windows.load_segments()
    _G.update(seg=seg_path, n=len(I), run_ix=I["run_ix"].to_numpy(), norm=norm, S=S, bad=windows.bad_channels(S),
              ptp=windows.trial_ptp(), samples=(lo, hi),
              tr=windows.train_stats(X, dev_rows) if norm == "train" else None)
    tmp = cache.with_name(cache.name + ".tmp")           # written under a temporary name so a stopped run leaves no half file
    out = np.memmap(tmp, dtype=np.float16, mode="w+", shape=(len(I), config.N_CH, hi - lo))
    del out
    _G["out"] = tmp
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(8) as pool:
        futs = [pool.submit(_chunk_win, (a, min(a + CHUNK, len(I)))) for a in range(0, len(I), CHUNK)]
        done = tqdm(total=len(I), desc=f"window array {window} {norm}", unit="trial", smoothing=0.05)
        for f in as_completed(futs):
            done.update(f.result())
        done.close()
    out = np.memmap(tmp, dtype=np.float16, mode="r+", shape=(len(I), config.N_CH, hi - lo))
    out.flush(); del out
    tmp.rename(cache)
    return np.memmap(cache, dtype=np.float16, mode="r", shape=(len(I), config.N_CH, hi - lo))


def _eegnet(torch, n_times, hist_dim, drop=0.4, kernel=25):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.feat = nn.Sequential(
                nn.Conv2d(1, 16, (1, kernel), padding=(0, kernel // 2), bias=False), nn.BatchNorm2d(16),
                nn.Conv2d(16, 32, (config.N_CH, 1), groups=16, bias=False), nn.BatchNorm2d(32), nn.ELU(),
                nn.AvgPool2d((1, 4)), nn.Dropout(drop),
                nn.Conv2d(32, 32, (1, 16), padding=(0, 8), groups=32, bias=False), nn.Conv2d(32, 32, 1, bias=False),
                nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop), nn.Flatten())
            n = self.feat(torch.zeros(2, 1, config.N_CH, n_times)).shape[1]
            self.hist = nn.Sequential(nn.Linear(hist_dim, 16), nn.ReLU()) if hist_dim else None
            self.head = nn.Linear(n + (16 if hist_dim else 0), 1)

        def forward(self, x, h=None):
            f = self.feat(x.unsqueeze(1))
            if self.hist is not None:
                f = torch.cat([f, self.hist(h)], 1)
            return self.head(f).squeeze(1)

    return Net()


def fit_cnn(Xg, Hg, y, tr, va, seed, epochs, batch=512, hp=None):
    """Train on rows `tr`, early-stop on rows `va` (a different set of children). Xg: GPU float16 tensor
    (rows, channels, samples); Hg: GPU float32 history features or None; y: standardized targets (GPU).
    Returns a predict function over row indices."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True            # fixed input sizes: let cuDNN pick the fastest kernels
    torch.set_float32_matmul_precision("high")
    dev = Xg.device
    hp = {**config.CNN_HP, **(hp or {})}
    net = _eegnet(torch, Xg.shape[2], 0 if Hg is None else Hg.shape[1], hp["drop"], hp["kernel"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    steps = epochs * (-(-len(tr) // batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps)
    tr_t, va_t = torch.as_tensor(tr, device=dev), torch.as_tensor(va, device=dev)

    def run(idx, train):
        out = []
        net.train(train)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(idx), batch):
                j = idx[i:i + batch]
                out.append(net(Xg[j].float(), None if Hg is None else Hg[j]).float())
        return torch.cat(out)

    best, best_state, best_ep, last = np.inf, None, 0, np.inf
    bar = tqdm(range(epochs), desc="  epochs", leave=False)
    for ep in bar:
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        net.train()
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ((net(Xg[j].float(), None if Hg is None else Hg[j]).float() - y[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        v = float(((run(va_t, False) - y[va_t]) ** 2).mean())
        bar.set_postfix(val_mse=f"{v:.3f}", best=f"{min(best, v):.3f}")
        last = v
        if v < best:
            best, best_ep, best_state = v, ep, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    tqdm.write(f"  best epoch {best_ep + 1} of {epochs}: validation MSE {best:.4f} (last epoch {last:.4f}, standardized log RT)")

    def predict(idx):
        with torch.no_grad():
            return run(torch.as_tensor(idx, device=dev), False).cpu().numpy()
    return predict


def _quick_report(V, pred, y, folds, split, use):
    """Within-child skill and correlation on fold 0 (children the model never saw), against a constant."""
    msk = (split == "cv") & (folds == 0) & use & ~np.isnan(pred)
    d = pd.DataFrame({"pid": V["pid"].to_numpy()[msk], "y": y[msk], "p": pred[msk]})
    g = d.groupby("pid")
    yc, pc = d["y"] - g["y"].transform("mean"), d["p"] - g["p"].transform("mean")
    e = d["y"] - d["p"]
    within_model = ((e - e.groupby(d["pid"]).transform("mean")) ** 2).sum()
    within_const = (yc ** 2).sum()
    print(f"\nquick check, challenge window, EEG only, fold 0 ({len(d)} trials, {d['pid'].nunique()} children):")
    print(f"  within-child skill vs a constant: {1 - within_model / within_const:+.4f}  (0 = no momentary information; ridge got about 0)")
    print(f"  within-child correlation of prediction and log RT: {np.corrcoef(yc, pc)[0, 1]:+.3f}")
    print(f"  total skill vs the training mean: {1 - ((d['y'] - d['p']) ** 2).sum() / ((d['y'] - d['y'].mean()) ** 2).sum():+.4f}")


def run_cnn(T, S, seed=0, epochs=20, windows_=("pre", "challenge"), norms=None, quick=False, hp=None, tuned=False):
    import torch
    norms = norms or config.NORMS
    if quick:                                  # go/no-go: one fit, challenge window, EEG only, scored on fold 0
        windows_, norms = ("challenge",), ("run",)
    V = baselines.trial_table(T, S)
    seg_path, idx_path, _ = windows._paths()
    I = pd.read_csv(idx_path)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(I[keys + ["row"]], on=keys, how="left", validate="one_to_one")
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    H_all = baselines._x_history(V, V.loc[V["split"] == "cv", "y"].mean())[:, 1:].astype(np.float32)
    y_all = V["y"].to_numpy(float)
    folds, split = V["fold"].to_numpy(), V["split"].to_numpy()
    P = V[data_utils.PRED_KEYS].copy()
    for window in windows_:
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window in ("pre", "last1") else V["keep_eeg"].to_numpy()
        for norm in norms:
            Xg = torch.from_numpy(np.ascontiguousarray(window_arrays(window, norm, I, dev_rows)[V["row"].to_numpy()])).cuda()
            for variant in (("cnn",) if quick else ("cnn", "histcnn")):
                name = f"{variant}{'t' if tuned else ''}_{window}_{norm}"
                pred = np.full(len(V), np.nan)
                jobs = [(k, (split == "cv") & use & (folds != k), (split == "cv") & use & (folds == k))
                        for k in sorted(set(folds[split == "cv"]))]
                jobs.append((-1, (split == "cv") & use, (split == "test") & use))
                if quick:
                    jobs = jobs[:1]
                for k, trn, tst in tqdm(jobs, desc=name):
                    fs = sorted(set(folds[trn]))
                    val_fold = fs[(fs.index(k + 1) if (k + 1) in fs else 0)] if k >= 0 else fs[0]
                    tr, va = np.where(trn & (folds != val_fold))[0], np.where(trn & (folds == val_fold))[0]
                    m, sd = y_all[tr].mean(), y_all[tr].std()
                    yg = torch.as_tensor((y_all - m) / sd, dtype=torch.float32, device="cuda")
                    Hg = None
                    if variant == "histcnn":
                        hm, hs = H_all[tr].mean(0), H_all[tr].std(0); hs[hs < 1e-8] = 1
                        Hg = torch.as_tensor((H_all - hm) / hs, dtype=torch.float32, device="cuda")
                    f = fit_cnn(Xg, Hg, yg, tr, va, seed, epochs, hp=hp)
                    idx = np.where(tst)[0]
                    pred[idx] = f(idx) * sd + m
                P[name] = pred
                if quick:
                    _quick_report(V, pred, y_all, folds, split, use)
                    return None
            del Xg; torch.cuda.empty_cache()
    hist = data_utils.load_preds("baselines")[keys + ["history"]]
    return P.merge(hist, on=keys, how="left", validate="one_to_one")


def tune_cnn(T, S, epochs=12, seed=0):
    """Small hyperparameter search for the CNN, one setting changed at a time (config.CNN_TUNE), EEG only, last
    second before the target. Trains on folds 1 to 4 (a different fold of those stops the training) and scores
    fold 0. Writes cnn_tuned.json for 'cnn --tuned'. Fold 0 has now been used for choosing: score tuned models
    with 'evaluate ... --drop-fold 0'; the test release (R5) is never used."""
    import json
    import torch
    window, norm = "last1", "run"
    V, I = _with_eeg(baselines.trial_table(T, S))
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    y_all = V["y"].to_numpy(float)
    folds, split = V["fold"].to_numpy(), V["split"].to_numpy()
    use = (V["keep_eeg"] & V["keep_pre"]).to_numpy()
    Xg = torch.from_numpy(np.ascontiguousarray(window_arrays(window, norm, I, dev_rows)[V["row"].to_numpy()])).cuda()
    trn = (split == "cv") & use & (folds != 0)
    vf = sorted(set(folds[trn]))[0]
    tr, va = np.where(trn & (folds != vf))[0], np.where(trn & (folds == vf))[0]
    te = np.where((split == "cv") & use & (folds == 0))[0]
    m, sd = y_all[tr].mean(), y_all[tr].std()
    yg = torch.as_tensor((y_all - m) / sd, dtype=torch.float32, device="cuda")
    rows = []
    for name, over in config.CNN_TUNE:
        hp = {**config.CNN_HP, **over}
        tqdm.write(f"setting: {name}")
        p = fit_cnn(Xg, None, yg, tr, va, seed, epochs, hp=hp)(te) * sd + m
        d = pd.DataFrame({"pid": V["pid"].to_numpy()[te], "y": y_all[te], "p": p})
        g = d.groupby("pid")
        yc, pc = d["y"] - g["y"].transform("mean"), d["p"] - g["p"].transform("mean")
        e = d["y"] - d["p"]
        within = 1 - ((e - e.groupby(d["pid"]).transform("mean")) ** 2).sum() / (yc ** 2).sum()
        rows.append(dict(setting=name, within=within, corr=np.corrcoef(yc, pc)[0, 1],
                         total=1 - (e ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum(), **hp))
    R = pd.DataFrame(rows)
    print(f"\nfold 0 ({len(te)} trials), last second before the target, EEG only; within = within-child skill vs a constant")
    print(R.round(4).to_string(index=False))
    best = R.loc[R["within"].idxmax()]
    pick = best if best["within"] - R.loc[0, "within"] > config.TUNE_MARGIN else R.loc[0]
    print(f"\nchosen: {pick['setting']} (a setting must beat the base by more than {config.TUNE_MARGIN} to replace it)")
    out = config.RESULTS / "cnn_tuned.json"
    out.write_text(json.dumps({k: float(pick[k]) if k != "kernel" else int(pick[k]) for k in config.CNN_HP}))
    R.to_csv(config.RESULTS / "cnn_tune.csv", index=False)
    print(f"wrote {out}")
