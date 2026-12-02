"""Pipeline entry point. Run from final-project/ with the venv active.

    python main.py trials     build trials.csv and run_summary.csv
"""
import argparse

from src.config import PROCESSED, RT_MIN, RT_MAX, MIN_RUNS
from src.events import build_trials
from src.participants import load_participants


def cmd_trials(args):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    P = load_participants()
    T, S = build_trials(P)
    T.to_csv(PROCESSED / "trials.csv", index=False)
    S.to_csv(PROCESSED / "run_summary.csv", index=False)
    print(f"{len(S)} runs read, {int(S['usable'].sum())} usable, {len(T)} trials")
    print(f"rt_valid ({RT_MIN}-{RT_MAX} s): {int(T['rt_valid'].sum())} of {len(T)}")
    if "error" in S:
        print("runs with read errors:", int(S["error"].notna().sum()))
    C=T[T["in_cohort"]]
    print(f"cohort (>= {MIN_RUNS} runs): {C['pid'].nunique()} children, "
          f"{len(C)} trials, {int(C['rt_valid'].sum())} valid")

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("trials", help="build the trials table and run summary").set_defaults(func=cmd_trials)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
