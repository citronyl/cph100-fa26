"""Extra experiments after the main analysis. None of them changes the pre-set rule: a result counts as support
only if its within-child skill beats the matched control in CV with the same sign on R5.

    python main.py extra --label cluster|onset   EEG and history models for a no-response-streak label, matched controls included
    python main.py extra --context               EEG from earlier trials of the run added to the pre-window features
    python main.py extra --runlevel              run-level EEG against run-level behavior, within child
    python main.py extra --child-clusters        behavior-only cluster metrics per child against the attention score
Every command takes --smoke (a few children, files written as smoke_*) to test the code path first.
"""
import numpy as np
import pandas as pd

from . import baselines, config, data_utils

KEYS = ["pid", "run", "trial_n"]


def smoke_subset(T, S, per_group=12):
    """A few children from every split and fold, so every code path runs in a minute or two."""
    keep = S.groupby(["split", "fold"]).head(per_group)["pid"]
    return T[T["pid"].isin(keep)].copy(), S[S["pid"].isin(keep)].copy()


# ------------------------------------------------------------------------------------------ labels

def streaks(C):
    """Add to the cohort trials C (sorted by pid, run, trial_n):
      miss     1 if the trial had no press in the 2.4 s window
      slen     length of the no-response streak a miss belongs to (0 for an answered trial)
      cluster  1 if the trial is a no-response inside a streak of at least config.CLUSTER_MIN in a row
      onset    1 if the trial is the first no-response of such a streak
    The labels look at neighboring trials of the same run (they are labels, not features)."""
    C = C.copy()
    miss = (C["n_press"] == 0).astype(float)
    rid = C.groupby(["pid", "run"]).ngroup()
    sid = ((miss != miss.shift(1)) | (rid != rid.shift(1))).cumsum()
    size = miss.groupby(sid).transform("size")
    pos = C.groupby(sid).cumcount()
    C["miss"] = miss
    C["slen"] = np.where(miss == 1, size, 0)
    C["cluster"] = ((miss == 1) & (size >= config.CLUSTER_MIN)).astype(float)
    C["onset"] = ((C["cluster"] == 1) & (pos == 0)).astype(float)
    return C


def label_table(T, S, label):
    """Cohort trials that are a no-response or have a valid RT, y = the 0/1 label ('miss', 'cluster', 'onset'),
    behavior history, split and fold. Also returns the fill for missing history (mean log RT)."""
    C = T[T["in_cohort"]].sort_values(["pid", "run", "trial_n"]).reset_index(drop=True)
    C = C.join(baselines.history_features(C))                  # history first: it needs every trial
    C = streaks(C)
    V = C[(C["n_press"] == 0) | C["rt_valid"]].copy()
    V["y"] = V[label]
    missing = set(V["pid"]) - set(S["pid"])
    if missing:
        raise ValueError(f"{len(missing)} cohort children are not in splits.csv; rerun 'python main.py splits'")
    V = V.merge(S[["pid", "split", "fold"]], on="pid").reset_index(drop=True)
    return V, float(np.log(C.loc[C["rt_valid"], "rt"]).mean())


def run_label(T, S, label, norm="run", seed=0):
    """The miss-label models for a streak label. Per window (pre = the question, challenge = the control):
    {label}_hist_{w} / {label}_ghist_{w} (history only, ridge / boosting = the matched controls), {label}_eeg_*,
    {label}_histeeg_* (and g-prefixed boosting versions). Score:
        evaluate lab_<label> --keep pre eeg --vs <label>_ghist_pre     (boosting)
        evaluate lab_<label> --keep pre eeg --vs <label>_hist_pre      (ridge)"""
    from . import models
    V, fill = label_table(T, S, label)
    V, I = models._with_eeg(V)
    V["ceiling"] = baselines.trait_ceiling(V)
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    H = baselines._x_history(V, fill)[:, 1:].astype(np.float32)
    y = V["y"].to_numpy(float)
    P = V[data_utils.PRED_KEYS + ["ceiling"]].copy()
    P["global"] = models._oof(V, V["keep_eeg"].to_numpy(), lambda tr, te: np.full(int(te.sum()), y[tr].mean()), "global")
    for window in ("pre", "challenge"):
        use = (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window == "pre" else V["keep_eeg"].to_numpy()
        F = np.asarray(models.band_features(window, norm, I, dev_rows))[V["row"].to_numpy()]
        for name, X in (("hist", H), ("eeg", F), ("histeeg", np.hstack([H, F]))):
            P[f"{label}_{name}_{window}"] = models._ridge_oof(V, use, X, y, f"{label}_{name}_{window}")
            P[f"{label}_g{name}_{window}"] = models._gbm_oof(V, use, X, y, f"{label}_g{name}_{window}", seed)
    return P


# ---------------------------------------------------------------------------------------- context

def prior_mean(F, group, usable, k):
    """For every row, the mean of F over the k most recent EARLIER usable rows of the same group. Rows must be
    sorted by group, then time. NaN where no earlier usable row exists."""
    out = np.full(F.shape, np.nan, np.float32)
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], len(group)]
    for a, b in zip(starts, ends):
        pos = np.flatnonzero(usable[a:b])
        if not len(pos):
            continue
        cs = np.zeros((len(pos) + 1, F.shape[1]))
        np.cumsum(F[a:b][pos], axis=0, out=cs[1:])
        nb = np.searchsorted(pos, np.arange(b - a))           # usable rows strictly before each row
        lo = np.maximum(nb - k, 0)
        cnt = nb - lo
        ok = cnt > 0
        out[a:b][ok] = ((cs[nb] - cs[lo])[ok] / cnt[ok][:, None]).astype(np.float32)
    return out


def run_context(T, S, norm="run", seed=0):
    """Does EEG from earlier trials of the run (a longer timescale than one 2 s window) add anything?
    For k in config.CONTEXT_K: the mean pre-window band power of the k most recent earlier press-free trials of
    the same run is added to the trial's own pre-window features. All rows are the press-free pre set.
    Columns: hist_r / hist_g (history only, the matched controls), histeeg_r / histeeg_g (own pre window),
    histctx<k>_r / _g (own + context), ctx<k>_r / _g (context only; EEG only).
    Score: evaluate context --keep pre eeg --vs hist_g   and   --vs hist_r"""
    from . import models
    V, I, dev_rows, H = models._prep_rt(T, S)
    y = V["y"].to_numpy(float)
    use = (V["keep_eeg"] & V["keep_pre"]).to_numpy()
    F_all = np.asarray(models.band_features("pre", norm, I, dev_rows))
    Zv, _ = label_table(T, S, "miss")                           # every no-response or valid trial, sorted by child, run, trial
    Z, _ = models._with_eeg(Zv)
    FZ = F_all[Z["row"].to_numpy()]
    usable = (Z["keep_eeg"] & Z["keep_pre"]).to_numpy()
    group = Z.groupby(["pid", "run"]).ngroup().to_numpy()
    pos_of_row = np.full(len(I), -1)
    pos_of_row[Z["row"].to_numpy()] = np.arange(len(Z))
    F = F_all[V["row"].to_numpy()]
    wide = np.logspace(2, 7, 11)
    P = V[data_utils.PRED_KEYS].copy()
    P["hist_r"] = models._ridge_oof(V, use, H, y, "hist_r")
    P["hist_g"] = models._gbm_oof(V, use, H, y, "hist_g", seed)
    P["histeeg_r"] = models._ridge_oof(V, use, np.hstack([H, F]), y, "histeeg_r")
    P["histeeg_g"] = models._gbm_oof(V, use, np.hstack([H, F]), y, "histeeg_g", seed)
    for k in config.CONTEXT_K:
        ctx = prior_mean(FZ, group, usable, k)[pos_of_row[V["row"].to_numpy()]]
        ctx = np.where(np.isnan(ctx), F, ctx)                   # no earlier press-free trial: the trial's own window
        for name, X in ((f"histctx{k}", np.hstack([H, F, ctx])), (f"ctx{k}", ctx)):
            P[f"{name}_r"] = models._ridge_oof(V, use, X, y, f"{name}_r", wide)
            P[f"{name}_g"] = models._gbm_oof(V, use, X, y, f"{name}_g", seed)
    return P


# -------------------------------------------------------------------------------- shared helpers

def _fit_ridge_np(Xtr, ytr, Xte, lam=10.0):
    m, s = Xtr.mean(0), Xtr.std(0)
    s[s < 1e-8] = 1.0
    Z = (Xtr - m) / s
    ym = ytr.mean()
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (ytr - ym))
    return ((Xte - m) / s) @ w + ym


def _skills_ci(pid, y, preds, n_boot, rng, ref=None):
    """Skill = 1 - SSE / sum of squares of y, with 95% bootstrap intervals over children, for each model in preds
    (a dict name -> predictions), and the gain of every model over `ref` (a name in preds)."""
    codes, uniq = pd.factorize(pid)
    sse = {m: np.bincount(codes, (y - p) ** 2, len(uniq)) for m, p in preds.items()}
    ss = np.bincount(codes, y ** 2, len(uniq))
    idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    boot = {m: 1 - e[idx].sum(1) / ss[idx].sum(1) for m, e in sse.items()}
    rows = []
    for m in preds:
        pt = 1 - sse[m].sum() / ss.sum()
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        row = dict(model=m, skill=pt, lo=lo, hi=hi, children=len(uniq))
        if ref is not None and m != ref:
            g = boot[m] - boot[ref]
            glo, ghi = np.percentile(g, [2.5, 97.5])
            row.update(gain=pt - (1 - sse[ref].sum() / ss.sum()), gain_lo=glo, gain_hi=ghi)
        rows.append(row)
    return pd.DataFrame(rows)


def _oof_np(D, X, y, lam=10.0):
    """Out-of-fold predictions by child fold (CV) and for the held-out release (test), numpy ridge."""
    pred = np.full(len(D), np.nan)
    folds, split = D["fold"].to_numpy(), D["split"].to_numpy()
    cv = split == "cv"
    for k in sorted(set(folds[cv])):
        tr, te = cv & (folds != k), cv & (folds == k)
        pred[te] = _fit_ridge_np(X[tr], y[tr], X[te], lam)
    te = split == "test"
    if te.any():
        pred[te] = _fit_ridge_np(X[cv], y[cv], X[te], lam)
    return pred


# --------------------------------------------------------------------------------------- run level

def run_runlevel(T, S, min_trials=8, n_boot=500, seed=0):
    """Is a run's EEG state tied to the run's behavior, within a child? Per run (a child's three task blocks): the
    mean pre-window global band power (delta to gamma, averaged over channels and press-free trials) against the run's
    mean log RT and no-response rate. Everything is centered within the child, so only run-to-run differences are
    tested. 'nuisance' = run number, press-free trials in the run, share of the run's trials used (recording quality
    and length); the EEG models add to it. Skill = 1 - error / the child's own mean (0 = no run-level information).
    Runs with fewer than min_trials press-free trials are left out."""
    from . import models
    Zv, _ = label_table(T, S, "miss")
    Z, I = models._with_eeg(Zv)
    dev = Z.loc[(Z["split"] == "cv") & Z["keep_eeg"], "row"].to_numpy()
    F = np.asarray(models.band_features("pre", "run", I, dev))[Z["row"].to_numpy()]
    B = F.reshape(len(F), config.N_CH, -1).mean(1)
    bands = [f"b_{b}" for b in models.BANDS]
    Z = Z.assign(**{n: B[:, i] for i, n in enumerate(bands)})
    Z["logrt"] = np.log(Z["rt"].where(Z["rt_valid"]))
    use = Z["keep_eeg"] & Z["keep_pre"]
    beh = Z.groupby(["pid", "run"]).agg(split=("split", "first"), fold=("fold", "first"), n=("y", "size"),
                                         miss_rate=("y", "mean"), rt_mean=("logrt", "mean"))
    eeg = Z[use].groupby(["pid", "run"]).agg(n_use=("y", "size"), **{n: (n, "mean") for n in bands})
    R = beh.join(eeg, how="inner").reset_index()
    R = R[R["n_use"] >= min_trials].copy()
    R["share_used"] = R["n_use"] / R["n"]
    for r in (2, 3):
        R[f"run{r}"] = (R["run"] == r).astype(float)
    nuis = ["run2", "run3", "n_use", "share_used"]
    sets = {"nuisance": nuis, "nuisance+bands": nuis + bands, "nuisance+alpha": nuis + ["b_alpha"]}
    rng = np.random.default_rng(seed)
    out = []
    for outcome in ("rt_mean", "miss_rate"):
        D = R.dropna(subset=[outcome])
        D = D[D.groupby("pid")["run"].transform("size") >= 2].copy()
        cols = sorted(set(sum(sets.values(), [])) | {outcome})
        D[cols] = D[cols] - D.groupby("pid")[cols].transform("mean")        # within child
        y = D[outcome].to_numpy(float)
        for split in ("cv", "test"):
            preds = {m: _oof_np(D, D[c].to_numpy(float), y) for m, c in sets.items()}
            msk = (D["split"] == split).to_numpy()
            if not msk.any():
                continue
            T2 = _skills_ci(D["pid"].to_numpy()[msk], y[msk], {m: p[msk] for m, p in preds.items()}, n_boot, rng, "nuisance")
            out.append(T2.assign(outcome=outcome, split=split, runs=int(msk.sum())))
    Rn = pd.concat(out, ignore_index=True)
    show = Rn.copy()
    for c in ("skill", "lo", "hi", "gain", "gain_lo", "gain_hi"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:+.4f}")
    print(show[["outcome", "split", "model", "children", "runs", "skill", "lo", "hi", "gain", "gain_lo", "gain_hi"]].to_string(index=False))
    print("\nskill 0 = predicting the child's own mean for the run; gain = skill of the model minus the nuisance-only model.")
    return Rn


# ------------------------------------------------------------------ run level, quality controlled

def _run_table(T, S, min_trials=8):
    """One row per run (a child's task block): behavior, mean pre-window band power over channels, and recording
    quality of the same trials. Returns (table, band column names, quality column names)."""
    from . import models, windows
    Zv, _ = label_table(T, S, "miss")
    Z, I = models._with_eeg(Zv)
    _, _, St = windows.load_segments()
    bad = windows.bad_channels(St)
    dev = Z.loc[(Z["split"] == "cv") & Z["keep_eeg"], "row"].to_numpy()
    F = np.asarray(models.band_features("pre", "run", I, dev))[Z["row"].to_numpy()]
    B = F.reshape(len(F), config.N_CH, -1).mean(1)
    bands = [f"b_{b}" for b in models.BANDS]
    Z = Z.assign(**{n: B[:, i] for i, n in enumerate(bands)})
    Z = Z.merge(I[["row", "run_ix", "p2p_max", "p2p_med", "n_flat", "n_clip"]], on="row", how="left")
    Z = Z.merge(windows.load_eeg_flags()[windows.KEYS + ["n_masked"]], on=windows.KEYS, how="left")
    Z["logrt"] = np.log(Z["rt"].where(Z["rt_valid"]))
    Z["lp2p_med"], Z["lp2p_max"] = np.log1p(Z["p2p_med"]), np.log1p(Z["p2p_max"])
    Z["clip"] = (Z["n_clip"] > 0).astype(float)
    Z["masked_share"] = Z["n_masked"] / config.N_CH
    use = Z["keep_eeg"] & Z["keep_pre"]
    beh = Z.groupby(["pid", "run"]).agg(split=("split", "first"), fold=("fold", "first"), n=("y", "size"),
                                         miss_rate=("y", "mean"), rt_mean=("logrt", "mean"))
    eeg = Z[use].groupby(["pid", "run"]).agg(
        n_use=("y", "size"), run_ix=("run_ix", "first"), lp2p_med=("lp2p_med", "mean"), lp2p_max=("lp2p_max", "median"),
        clip=("clip", "mean"), masked_share=("masked_share", "mean"), flat_mean=("n_flat", "mean"),
        **{n: (n, "mean") for n in bands})
    R = beh.join(eeg, how="inner").reset_index()
    R = R[R["n_use"] >= min_trials].copy()
    rix = R["run_ix"].astype(int).to_numpy()
    R["n_bad"] = bad.sum(1)[rix]                                           # bad channels in the run
    R["log_rstd"] = np.log(np.median(St["rstd"], axis=1)[rix] + 1e-6)      # the run's overall signal scale (uV)
    qual = ["n_bad", "log_rstd", "lp2p_med", "lp2p_max", "clip", "masked_share", "flat_mean"]
    return R, bands, qual


def run_runlevel_qc(T, S, min_trials=8, n_boot=500, n_perm=200, seed=0):
    """The run-level EEG result, rechecked against recording quality. Within child (everything centered on the child's
    own runs), out of fold, for two outcomes (run miss rate, run mean log RT):
      nuisance           run number, press-free trials, share of the run's trials used
      nuisance+quality   + bad channels, signal scale, peak-to-peak (typical and worst), clipping, masked-channel share,
                         flat channels. THIS is the reference: what the recording alone explains.
      quality+bands      + the five band powers (mean over channels). The gain over the reference is the test.
      quality+<band>     one band at a time (exploratory; counts as more tests)
    Shuffle control: the band columns are permuted among the same child's runs (n_perm times) so they no longer belong
    to the behavior; the observed gain must sit above that null. Support only if the gain interval excludes 0 in CV, has
    the same sign on R5, and beats the shuffle null in both."""
    R, bands, qual = _run_table(T, S, min_trials)
    R["share_used"] = R["n_use"] / R["n"]
    for r in (2, 3):
        R[f"run{r}"] = (R["run"] == r).astype(float)
    nuis = ["run2", "run3", "n_use", "share_used"]
    qc = nuis + qual
    sets = {"nuisance": nuis, "nuisance+quality": qc, "quality+bands": qc + bands}
    sets.update({f"quality+{b[2:]}": qc + [b] for b in bands})
    ref = "nuisance+quality"
    rng = np.random.default_rng(seed)
    rows, nulls = [], []
    for outcome in ("miss_rate", "rt_mean"):
        D = R.dropna(subset=[outcome] + qual + bands)
        D = D[D.groupby("pid")["run"].transform("size") >= 2].sort_values(["pid", "run"]).reset_index(drop=True)
        cols = sorted(set(sum(sets.values(), [])) | {outcome})
        D[cols] = D[cols] - D.groupby("pid")[cols].transform("mean")
        y = D[outcome].to_numpy(float)
        preds = {m: _oof_np(D, D[c].to_numpy(float), y) for m, c in sets.items()}
        for split in ("cv", "test"):
            msk = (D["split"] == split).to_numpy()
            if not msk.any():
                continue
            T2 = _skills_ci(D["pid"].to_numpy()[msk], y[msk], {m: p[msk] for m, p in preds.items()}, n_boot, rng, ref)
            rows.append(T2.assign(outcome=outcome, split=split, runs=int(msk.sum())))
        # shuffle control: band columns permuted among a child's own runs (D is sorted by child, so blocks stay in place)
        codes = pd.factorize(D["pid"])[0]
        Xq, Xb = D[qc].to_numpy(float), D[bands].to_numpy(float)
        ss = {s: (y[(D["split"] == s).to_numpy()] ** 2).sum() for s in ("cv", "test")}

        def gain(p, s):
            m = (D["split"] == s).to_numpy()
            return (((y[m] - preds[ref][m]) ** 2).sum() - ((y[m] - p[m]) ** 2).sum()) / ss[s]
        obs = {s: gain(preds["quality+bands"], s) for s in ss}
        null = {s: [] for s in ss}
        for _ in range(n_perm):
            order = np.lexsort((rng.random(len(D)), codes))
            p = _oof_np(D, np.hstack([Xq, Xb[order]]), y)
            for s in ss:
                null[s].append(gain(p, s))
        for s in ss:
            nv = np.array(null[s])
            nulls.append(dict(outcome=outcome, split=s, observed_gain=obs[s], null_mean=nv.mean(),
                              null_95th=np.percentile(nv, 95), p=(1 + (nv >= obs[s]).sum()) / (1 + len(nv)), n_perm=len(nv)))
    Rn = pd.concat(rows, ignore_index=True)
    show = Rn.copy()
    for c in ("skill", "lo", "hi", "gain", "gain_lo", "gain_hi"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:+.4f}")
    print(show[["outcome", "split", "model", "children", "runs", "skill", "lo", "hi", "gain", "gain_lo", "gain_hi"]].to_string(index=False))
    N = pd.DataFrame(nulls)
    print("\nshuffle control (bands permuted among a child's own runs):")
    print(N.round(4).to_string(index=False))
    print("\nskill 0 = the child's own mean for the run; gain = skill minus the nuisance+quality model.")
    return Rn, N


# ------------------------------------------------------------------------------------ child level

def _child_metrics(D):
    """Behavior-only metrics per child from cohort trials D (with streaks columns and logrt)."""
    g = D.groupby("pid")
    n, miss = g.size(), g["miss"].sum()
    in_cl, n_cl = g["cluster"].sum(), g["onset"].sum()
    M = pd.DataFrame({
        "miss_rate": miss / n,
        "cluster_rate": 100 * n_cl / n,                                    # streaks per 100 trials
        "share_in_cluster": (in_cl / miss.where(miss > 0)).fillna(0.0),
        "mean_cluster_len": (in_cl / n_cl.where(n_cl > 0)).fillna(0.0),
        "longest": D.assign(sl=D["slen"]).groupby("pid")["sl"].max(),
        "rt_mean": g["logrt"].mean(),
        "rt_sd": g["logrt"].std(),
    })
    return M


def child_cluster_test(T, S, P, n_boot=1000, seed=0):
    """Child-level test without EEG. (1) Split-half reliability of the cluster metrics across a child's runs
    (runs 1 and 3 against run 2). (2) Out-of-fold prediction of the parent-reported attention score (CBCL-derived,
    an informant report, not a diagnosis) from age + sex, then with miss rate, with cluster metrics, with RT mean and
    SD. R2 is against the training mean; intervals are bootstrapped over children."""
    C = T[T["in_cohort"]].sort_values(["pid", "run", "trial_n"]).reset_index(drop=True)
    C = streaks(C)
    C["logrt"] = np.log(C["rt"].where(C["rt_valid"]))
    C["rk"] = C.groupby("pid")["run"].rank(method="dense")
    M = _child_metrics(C)
    A, B = _child_metrics(C[C["rk"] % 2 == 1]), _child_metrics(C[C["rk"] % 2 == 0])
    both = A.index.intersection(B.index)
    rel = pd.DataFrame({m: [A.loc[both, m].corr(B.loc[both, m], method="spearman")] for m in M.columns},
                       index=["split-half rho"]).T
    rel["children"] = len(both)
    print("split-half reliability across runs (Spearman; halves are unequal, so this understates the full-length value):")
    print(rel.round(3).to_string())

    att = P.set_index("participant_id")["attention"]
    D = S.set_index("pid")[["age", "sex", "split", "fold"]].join(M).join(att).dropna(subset=["attention"]).reset_index()
    print(f"\nchildren with an attention score: {len(D)} of {len(S)}")
    base = [D["age"].to_numpy(float), D["age"].to_numpy(float) ** 2, (D["sex"] == "M").to_numpy(float)]
    sets = {"age+sex": base,
            "+miss rate": base + [D["miss_rate"].to_numpy()],
            "+cluster metrics": base + [D["miss_rate"].to_numpy()] + [D[c].to_numpy() for c in ("cluster_rate", "share_in_cluster", "mean_cluster_len", "longest")],
            "+RT mean, SD": base + [D["miss_rate"].to_numpy(), D["rt_mean"].fillna(D["rt_mean"].mean()).to_numpy(), D["rt_sd"].fillna(D["rt_sd"].mean()).to_numpy()]}
    y = D["attention"].to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = []
    for split in ("cv", "test"):
        msk = (D["split"] == split).to_numpy()
        if msk.sum() < 20:
            continue
        preds = {m: _oof_np(D, np.column_stack(c), y) for m, c in sets.items()}
        # R2 against the training mean = 1 - SSE / SS around the mean of the CV children
        ctr = y[(D["split"] == "cv").to_numpy()].mean()
        codes, uniq = pd.factorize(D["pid"].to_numpy()[msk])
        ss = np.bincount(codes, (y[msk] - ctr) ** 2, len(uniq))
        sse = {m: np.bincount(codes, (y[msk] - p[msk]) ** 2, len(uniq)) for m, p in preds.items()}
        idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
        boot = {m: 1 - e[idx].sum(1) / ss[idx].sum(1) for m, e in sse.items()}
        for m in preds:
            r2 = 1 - sse[m].sum() / ss.sum()
            lo, hi = np.percentile(boot[m], [2.5, 97.5])
            row = dict(split=split, model=m, children=len(uniq), r2=r2, lo=lo, hi=hi)
            if m != "age+sex":
                d = boot[m] - boot["age+sex"]
                row.update(gain=r2 - (1 - sse["age+sex"].sum() / ss.sum()), gain_lo=np.percentile(d, 2.5), gain_hi=np.percentile(d, 97.5))
            rows.append(row)
    R = pd.DataFrame(rows)
    print("\nattention score, out-of-fold R2 against the training mean (gain over age+sex):")
    print(R.round(4).to_string(index=False))
    return R
