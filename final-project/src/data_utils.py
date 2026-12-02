import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

TRIALS_FILE = config.PROCESSED / "trials.csv"
RUNS_FILE = config.PROCESSED / "run_summary.csv"
SPLITS_FILE = config.PROCESSED / "splits.csv"

# every predictions file starts with these columns, then one column per model
PRED_KEYS = ["pid", "rel", "run", "trial_n", "age", "sex", "split", "fold", "y"]

FLAG_COLS = [f"{config.TASK}_{r}" for r in config.RUNS]

MARKER = "value"                      # column holding the marker names
START = "contrastTrial_start"
TARGETS = ("left_target", "right_target")
PRESSES = ("left_buttonPress", "right_buttonPress")
TRIAL_COLS = ["trial_n", "side", "target_onset", "press_onset", "rt", "feedback", "n_press"]


# ---------------------------------------------------------------- participants

def load_participants(raw=None):
    """Stack the per-release participants.tsv files. rel_folder is the trusted release label."""
    raw = raw or config.RAW
    parts = []
    for rel in config.RELEASES:
        f = raw / f"{rel}_L100_bdf" / "participants.tsv"
        if not f.exists():
            warnings.warn(f"missing {f}")
            continue
        df = pd.read_csv(f, sep="\t")
        df["rel_folder"] = rel
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def flags_long(P):
    """One row per child and run: participant_id, rel_folder, run (int), flag."""
    L = P.melt(id_vars=["participant_id", "rel_folder"], value_vars=FLAG_COLS,
               var_name="run", value_name="flag")
    L["run"] = L["run"].str[-1].astype(int)
    return L


def n_available(P):
    """Number of available contrast runs (0 to 3) per child."""
    return (P[FLAG_COLS] == "available").sum(axis=1)


# ----------------------------------------------------------------------- files

def run_paths(rel, pid, run, raw=None):
    raw = raw or config.RAW
    sid = pid if pid.startswith("sub-") else f"sub-{pid}"
    base = raw / f"{rel}_L100_bdf" / sid / "eeg" / f"{sid}_task-{config.TASK}_run-{run}"
    return Path(f"{base}_eeg.bdf"), Path(f"{base}_events.tsv")


def disk_check(P, raw=None):
    """One row per child and run: the flag and whether the bdf and events files exist."""
    rows = []
    for r in P.itertuples():
        for run in config.RUNS:
            flag = getattr(r, f"{config.TASK}_{run}")
            bdf, ev = run_paths(r.rel_folder, r.participant_id, run, raw)
            rows.append(dict(rel=r.rel_folder, pid=r.participant_id, run=run,
                             flag=flag, bdf=bdf.exists(), events=ev.exists()))
    D = pd.DataFrame(rows)
    D["files"] = D["bdf"].astype(str) + "/" + D["events"].astype(str)
    return D


def red_flags(D):
    """Flag-versus-file mismatches: one row each with ID, release, run, issue."""
    a = D[(D["flag"] == "available") & ~D["bdf"]].assign(issue="available_no_bdf")
    b = D[(D["flag"] == "available") & D["bdf"] & ~D["events"]].assign(issue="available_no_events")
    c = D[(D["flag"] == "unavailable") & D["bdf"]].assign(issue="unavailable_has_bdf")
    out = pd.concat([a, b, c])[["pid", "rel", "run", "issue"]]
    return out.sort_values(["rel", "pid", "run"]).reset_index(drop=True)


def child_missing(D):
    """Per child: available runs and how many of them have no bdf."""
    avail = D[D["flag"] == "available"].groupby("pid").size().rename("n_avail")
    miss = D[(D["flag"] == "available") & ~D["bdf"]].groupby("pid").size().rename("n_missing")
    return pd.concat([avail, miss], axis=1).fillna(0).astype(int)


# --------------------------------------------------------------------- trials

def read_events(path):
    ev = pd.read_csv(path, sep="\t", na_values="n/a")
    ev = ev[["onset", MARKER, "feedback"]]
    return ev.sort_values("onset", kind="stable").reset_index(drop=True)


def pair_trials(ev):
    """One row per target. The press is the first press after the target and
    before the next contrastTrial_start; no press in that window means missed."""
    starts = ev.loc[ev[MARKER] == START, "onset"].to_numpy()
    tgt = ev[ev[MARKER].isin(TARGETS)]
    prs = ev[ev[MARKER].isin(PRESSES)]
    p_on = prs["onset"].to_numpy()
    p_fb = prs["feedback"].to_numpy()
    in_window = np.zeros(len(prs), dtype=bool)

    rows = []
    for n, (t_on, side) in enumerate(zip(tgt["onset"], tgt[MARKER])):
        later = starts[starts > t_on]
        end = later[0] if len(later) else np.inf
        idx = np.flatnonzero((p_on > t_on) & (p_on < end))
        in_window[idx] = True
        if len(idx):
            press_on, fb = p_on[idx[0]], p_fb[idx[0]]
        else:
            press_on, fb = np.nan, np.nan
        rows.append(dict(trial_n=n, side=side, target_onset=t_on,
                         press_onset=press_on, rt=press_on - t_on,
                         feedback=fb, n_press=len(idx)))
    trials = pd.DataFrame(rows, columns=TRIAL_COLS)

    n_paired = int((trials["n_press"] > 0).sum())
    summary = dict(
        n_targets=len(trials),
        n_paired=n_paired,
        n_missed=len(trials) - n_paired,
        n_extra_press=int((trials["n_press"] - 1).clip(lower=0).sum()),
        n_orphan_press=int((~in_window).sum()),
        usable=bool(len(tgt) > 0 and len(prs) > 0),   # events hold both marker types
    )
    return trials, summary


def build_trials(P, raw=None):
    """Trials table (one row per target) and per-run summary, for runs flagged
    available that have both files on disk."""
    D = disk_check(P, raw)
    todo = D[(D["flag"] == "available") & D["bdf"] & D["events"]]
    all_trials, all_summ = [], []
    for r in todo.itertuples():
        ids = dict(rel=r.rel, pid=r.pid, run=r.run)
        try:
            ev = read_events(run_paths(r.rel, r.pid, r.run, raw)[1])
            trials, s = pair_trials(ev)
        except Exception as e:                      # keep going; the error is a red flag
            all_summ.append({**ids, "usable": False, "error": str(e)})
            continue
        all_summ.append({**ids, **s})
        if s["usable"]:
            all_trials.append(trials.assign(**ids))

    T = pd.concat(all_trials, ignore_index=True)
    T["rt_valid"] = T["rt"].between(config.RT_MIN, config.RT_MAX)   # NaN (missed) counts as invalid
    demo = P[["participant_id", "age", "sex"]].rename(columns={"participant_id": "pid"})
    T = T.merge(demo, on="pid", how="left")
    runs = T.groupby("pid")["run"].nunique()
    T["in_cohort"] = T["pid"].map(runs).ge(config.MIN_RUNS)
    first = ["rel", "pid", "run", "age", "sex"]
    T = T[first + [c for c in T.columns if c not in first]]
    return T, pd.DataFrame(all_summ)


def report_trials(T, S):
    print(f"{len(S)} runs read, {int(S['usable'].sum())} usable, {len(T)} trials")
    print(f"rt_valid ({config.RT_MIN}-{config.RT_MAX} s): {int(T['rt_valid'].sum())} of {len(T)}")
    if "error" in S:
        print("runs with read errors:", int(S["error"].notna().sum()))
    C = T[T["in_cohort"]]
    print(f"cohort (>= {config.MIN_RUNS} runs): {C['pid'].nunique()} children, "
          f"{len(C)} trials, {int(C['rt_valid'].sum())} valid")


# --------------------------------------------------------------------- splits

def children(T):
    """One row per cohort child: release, age, sex, runs, trial counts."""
    C = T[T["in_cohort"]]
    return (C.groupby("pid")
             .agg(rel=("rel", "first"), age=("age", "first"), sex=("sex", "first"),
                  n_runs=("run", "nunique"), n_trials=("rt", "size"),
                  n_valid=("rt_valid", "sum"))
             .reset_index())


def make_splits(T, held_out=None, n_folds=None, seed=None):
    """Child-level split. Every child of the held-out release is test; the other
    children get a CV fold, dealt out within each release so every fold has a
    similar release mix. No child ever appears in two groups."""
    held_out = held_out or config.HELD_OUT
    n_folds = n_folds or config.N_FOLDS
    seed = config.SEED if seed is None else seed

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


def check_splits(S, held_out=None, n_folds=None):
    """Raise if the split leaks a child or the held-out release."""
    held_out = held_out or config.HELD_OUT
    n_folds = n_folds or config.N_FOLDS
    assert S["pid"].is_unique, "a child appears more than once"
    test, cv = S[S["split"] == "test"], S[S["split"] == "cv"]
    assert (test["rel"] == held_out).all(), "test holds a child from another release"
    assert (cv["rel"] != held_out).all(), "held-out release leaked into CV"
    assert set(cv["fold"]) == set(range(n_folds)), "a CV fold is empty"
    assert (test["fold"] == -1).all(), "test children must not have a fold"


def report_splits(S):
    """Counts per split and fold, plus release balance."""
    G = S.assign(group=np.where(S["split"] == "test", "test", "fold " + S["fold"].astype(str)))
    print(G.groupby("group").agg(children=("pid", "size"), trials=("n_trials", "sum"),
                                 valid=("n_valid", "sum"), mean_age=("age", "mean"),
                                 pct_male=("sex", lambda s: (s == "M").mean() * 100)).round(2))
    cv = S[S["split"] == "cv"]
    print(pd.crosstab(cv["rel"], cv["fold"]))
    print("children without a valid RT:", int((S["n_valid"] == 0).sum()))


# ------------------------------------------------------------------ read/write

def _write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"wrote {path}")


def save_trials(T, S):
    _write(T, TRIALS_FILE)
    _write(S, RUNS_FILE)


def load_trials():
    return pd.read_csv(TRIALS_FILE)


def save_splits(S):
    _write(S, SPLITS_FILE)


def load_splits():
    return pd.read_csv(SPLITS_FILE)


def save_preds(name, P):
    """One predictions file per model family: PRED_KEYS columns, then the model columns."""
    _write(P, config.RESULTS / f"preds_{name}.csv")


def load_preds(name):
    return pd.read_csv(config.RESULTS / f"preds_{name}.csv")