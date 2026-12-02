import warnings
import pandas as pd

from .config import RAW, RELEASES, RUNS, TASK

FLAG_COLS = [f"{TASK}_{r}" for r in RUNS]


def load_participants(raw=RAW):
    """Stack the per-release participants.tsv files. rel_folder is the trusted release label."""
    parts = []
    for rel in RELEASES:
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
