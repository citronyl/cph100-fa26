from pathlib import Path
import pandas as pd

from .config import RAW, RUNS, TASK


def run_paths(rel, pid, run, raw=RAW):
    sid = pid if pid.startswith("sub-") else f"sub-{pid}"
    base = raw / f"{rel}_L100_bdf" / sid / "eeg" / f"{sid}_task-{TASK}_run-{run}"
    return Path(f"{base}_eeg.bdf"), Path(f"{base}_events.tsv")


def disk_check(P, raw=RAW):
    """One row per child and run: the flag and whether the bdf and events files exist."""
    rows = []
    for r in P.itertuples():
        for run in RUNS:
            flag = getattr(r, f"{TASK}_{run}")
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
