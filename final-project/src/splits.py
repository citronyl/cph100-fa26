import numpy as np
import pandas as pd
from .config import PROCESSED, HELD_OUT, N_FOLDS, SEED
SPLITS_FILE = PROCESSED / "splits.csv"
def children(T):
    """One row per cohort child: release, age, sex, runs, trial counts."""
    C = T[T["in_cohort"]]
    return (C.groupby("pid")
             .agg(rel=("rel", "first"), age=("age", "first"), sex=("sex", "first"),
                  n_runs=("run", "nunique"), n_trials=("rt", "size"),
                  n_valid=("rt_valid", "sum"))
             .reset_index())
def make_splits(T, held_out=HELD_OUT, n_folds=N_FOLDS, seed=SEED):
    """Child-level split. Every child of the held-out release is test; the other
    children get a CV fold, dealt out within each release so every fold has a
    similar release mix. No child ever appears in two groups."""
    S = children(T)
    S["split"] = np.where(S["rel"] == held_out, "test", "cv")
    rng = np.random.default_rng(seed)
    fold_of, offset = {}, 0                        # offset keeps fold sizes within 1 of each other
    cv_rels = sorted(S.loc[S["split"] == "cv", "rel"].unique(), key=lambda r: int(r[1:]))
    for rel in cv_rels:
        ids = np.sort(S.loc[(S["split"] == "cv") & (S["rel"] == rel), "pid"].to_numpy())
        for i, pid in enumerate(rng.permutation(ids)):
            fold_of[pid] = (offset + i) % n_folds
        offset += len(ids)
    S["fold"] = S["pid"].map(fold_of).fillna(-1).astype(int)
    return S.sort_values(["split", "fold", "rel", "pid"]).reset_index(drop=True)
def check_splits(S, held_out=HELD_OUT, n_folds=N_FOLDS):
    """Raise if the split leaks a child or the held-out release."""
    assert S["pid"].is_unique, "a child appears more than once"
    test, cv = S[S["split"] == "test"], S[S["split"] == "cv"]
    assert (test["rel"] == held_out).all(), "test holds a child from another release"
    assert (cv["rel"] != held_out).all(), "held-out release leaked into CV"
    assert set(cv["fold"]) == set(range(n_folds)), "a CV fold is empty"
    assert (test["fold"] == -1).all(), "test children must not have a fold"
def summarize(S):
    """Counts per split and fold, plus release balance."""
    G = S.assign(group=np.where(S["split"] == "test", "test", "fold " + S["fold"].astype(str)))
    print(G.groupby("group").agg(children=("pid", "size"), trials=("n_trials", "sum"),
                                 valid=("n_valid", "sum"), mean_age=("age", "mean"),
                                 pct_male=("sex", lambda s: (s == "M").mean() * 100)).round(2))
    cv = S[S["split"] == "cv"]
    print(pd.crosstab(cv["rel"], cv["fold"]))
    print("children without a valid RT:", int((S["n_valid"] == 0).sum()))
def load_splits(path=SPLITS_FILE):
    return pd.read_csv(path)