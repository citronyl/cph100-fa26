import numpy as np
import pandas as pd

from . import config, data_utils

N_BOOT = 1000
AGE_BANDS = [5, 7, 9, 11, 13, 15, 23]
REF = "global"       # child-constant baseline that every skill is measured against
HIST = "history"    # model the vs_hist columns compare against (set by --vs)
BENCH = "ceiling"    # oracle benchmark: the child's mean log RT from their other runs
ID = ["pid", "run", "trial_n"]


def model_columns(P):
    """Every column that is not a key is a model's prediction."""
    return [c for c in P.columns if c not in data_utils.PRED_KEYS]


def with_reference(P):
    """Add the global and ceiling columns from the baselines file if P lacks them,
    so any model file can be scored against them (inner join: shared trials only)."""
    need = [c for c in (REF, BENCH) if c not in P.columns]
    if not need:
        return P
    return P.merge(data_utils.load_preds("baselines")[ID + need], on=ID)


def child_stats(P, models):
    """Per child and model: trial count, sum of errors, sum of squared errors (e = y - prediction)."""
    E = pd.DataFrame({m: P["y"].to_numpy() - P[m].to_numpy() for m in models})
    pid = P["pid"].to_numpy()
    n = E.groupby(pid).size().to_numpy(float)
    s1 = E.groupby(pid).sum().to_numpy()
    s2 = (E ** 2).groupby(pid).sum().to_numpy()
    return n, s1, s2


def _skills(tot, btw, ref):
    """Skill = 1 - error / the reference model's error, for the total squared error and
    its between-child and within-child parts (tot = btw + wit exactly).
    Works on (models,) sums or on (boot, models) sums."""
    wit = tot - btw
    return dict(total=1 - tot / tot[..., [ref]],
                between=1 - btw / btw[..., [ref]],
                within=1 - wit / wit[..., [ref]])


def score(P, models, n_boot=N_BOOT, seed=None):
    """One row per model. Skills are point estimates with 95% bootstrap intervals
    from resampling children (the child is the unit, not the trial)."""
    n, s1, s2 = child_stats(P, models)
    tot_c, btw_c = s2, s1 ** 2 / n[:, None]        # per-child total and between-child squared error
    ref = models.index(REF)
    point = _skills(tot_c.sum(0), btw_c.sum(0), ref)

    rng = np.random.default_rng(config.SEED if seed is None else seed)
    idx = rng.integers(0, len(n), (n_boot, len(n)))
    boot = _skills(tot_c[idx].sum(1), btw_c[idx].sum(1), ref)

    sd = P["y"].std(ddof=0)
    bench = models.index(BENCH) if BENCH in models else None
    rows = []
    for j, m in enumerate(models):
        row = dict(model=m, children=len(n), trials=int(n.sum()),
                   nrmse=np.sqrt(tot_c[:, j].sum() / n.sum()) / sd)
        for k in ("total", "between", "within"):
            lo, hi = np.percentile(boot[k][:, j], [2.5, 97.5])
            row.update({k: point[k][j], f"{k}_lo": lo, f"{k}_hi": hi})
        if bench is not None:                      # total skill minus the ceiling's
            d = boot["total"][:, j] - boot["total"][:, bench]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row.update(vs_ceiling=point["total"][j] - point["total"][bench],
                       vs_ceiling_lo=lo, vs_ceiling_hi=hi)
        if HIST in models:                         # EEG on top of behavior history: difference from HIST
            h = models.index(HIST)
            for k in ("total", "within"):
                dk = boot[k][:, j] - boot[k][:, h]
                lo, hi = np.percentile(dk, [2.5, 97.5])
                row.update({f"vs_hist_{k}": point[k][j] - point[k][h], f"vs_hist_{k}_lo": lo, f"vs_hist_{k}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def keep_subset(P, rules):
    """Keep only trials that pass every rule in `rules` ('pre': press-free pre-target window, from
    `main.py windows`; 'eeg': usable EEG, from `main.py windows --cut`), so every model is scored on the
    same trials."""
    from . import windows                              # local import: windows imports this module
    sources = {"pre": (windows.load_flags, "keep_pre"), "eeg": (windows.load_eeg_flags, "keep_eeg")}
    n0 = len(P)
    for rule in rules:
        load, col = sources[rule]
        P = P.merge(load()[ID + [col]], on=ID, how="left", validate="one_to_one")
        if P[col].isna().any():
            raise ValueError(f"{int(P[col].isna().sum())} trials have no '{rule}' flag; rerun main.py windows")
        P = P[P[col].astype(bool)].drop(columns=col)
    print(f"keep={'+'.join(rules)}: scoring {len(P)} of {n0} trials ({100 * (1 - len(P) / n0):.1f}% dropped)")
    return P


def evaluate(P, by=None, n_boot=N_BOOT, min_children=20, keep=None, drop_fold=None, only=None):
    """Score every model column. Without `by`: CV (out-of-fold), test (held-out release)
    and both pooled. With `by` (age_band, sex or rel): the pooled predictions per subgroup.
    With `keep` (a list of 'pre' and/or 'eeg'): only trials that pass those rules (see windows.py)."""
    P = with_reference(P)
    if only:                                   # keep the keys, the references and the models whose names start with these
        P = P[[c for c in P.columns if c in data_utils.PRED_KEYS or c in (REF, BENCH, HIST) or any(c.startswith(o) for o in only)]]
    if keep:
        P = keep_subset(P, keep)
    if drop_fold is not None:                  # a CV fold used to choose settings is left out of every model's score
        n0 = len(P)
        P = P[~((P["split"] == "cv") & (P["fold"] == drop_fold))]
        print(f"drop-fold {drop_fold}: scoring {len(P)} of {n0} trials")
    models = model_columns(P)
    ok = P[models].notna().all(axis=1)
    print(f"{int((~ok).sum())} trials dropped: some model has no prediction for them")
    P = P[ok].copy()
    P["age_band"] = pd.cut(P["age"], AGE_BANDS, right=False).astype(str)
    P["age_group"] = np.where(P["age"] < 11, "5-10", "11+")

    if by is None:
        groups = [("cv", P[P["split"] == "cv"]), ("test", P[P["split"] == "test"]), ("all", P)]
    else:
        groups = [(f"{by}={g}", G) for g, G in P.groupby(by)]
    out = []
    for label, G in groups:
        if G["pid"].nunique() < min_children:
            print(f"skipped {label}: fewer than {min_children} children")
            continue
        out.append(score(G, models, n_boot).assign(group=label))
    return pd.concat(out, ignore_index=True)


def _fmt(R, k):
    return R.apply(lambda r: f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]", axis=1)


def report(R):
    """Skills are fractions of the reference model's error removed; 0 = no better than it."""
    T = R[["group", "model", "children", "trials"]].copy()
    T["nrmse"] = R["nrmse"].round(3)
    for k in ("total", "between", "within", "vs_ceiling", "vs_hist_total", "vs_hist_within"):
        if k not in R:
            continue
        T[k] = _fmt(R, k)
    print(T.to_string(index=False))
    print(f"\nskill = 1 - error / error of '{REF}'; between = each child's mean error, "
          "within = what is left after removing it.")
    print(f"'{BENCH}' varies by run (leave one run out), so its within-child number is run-to-run "
          "noise; read it as a between-child benchmark.")


def save(R, name, by=None, keep=None, drop_fold=None):
    path = config.RESULTS / (f"eval_{name}{'_' + by if by else ''}{'_keep-' + '-'.join(keep) if keep else ''}"
                             f"{'_nofold' + str(drop_fold) if drop_fold is not None else ''}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    R.to_csv(path, index=False)
    print(f"wrote {path}")