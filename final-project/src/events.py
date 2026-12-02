import numpy as np
import pandas as pd

from .config import RAW, RT_MIN, RT_MAX, MIN_RUNS
from .files import disk_check, run_paths

MARKER = "value"                      # column holding the marker names
START = "contrastTrial_start"
TARGETS = ("left_target", "right_target")
PRESSES = ("left_buttonPress", "right_buttonPress")

TRIAL_COLS = ["trial_n", "side", "target_onset", "press_onset", "rt", "feedback", "n_press"]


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


def build_trials(P, raw=RAW):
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
    T["rt_valid"] = T["rt"].between(RT_MIN, RT_MAX)   # NaN (missed) counts as invalid
    demo = P[["participant_id", "age", "sex"]].rename(columns={"participant_id": "pid"})
    T = T.merge(demo, on="pid", how="left")
    runs = T.groupby("pid")["run"].nunique()
    T["in_cohort"] = T["pid"].map(runs).ge(MIN_RUNS)
    first = ["rel", "pid", "run", "age", "sex"]
    T = T[first + [c for c in T.columns if c not in first]]
    return T, pd.DataFrame(all_summ)