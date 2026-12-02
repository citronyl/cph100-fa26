"""Build the trials table and per-run event summary.
Usage, from final-project/ with the venv active: python scripts/build_trials.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROCESSED
from src.events import build_trials
from src.participants import load_participants


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    P = load_participants()
    T, S = build_trials(P)
    T.to_csv(PROCESSED / "trials.csv", index=False)
    S.to_csv(PROCESSED / "run_summary.csv", index=False)
    print(f"{len(S)} runs read, {int(S['usable'].sum())} usable, {len(T)} trials")
    print(f"rt_valid ({0.2}-{6.0} s): {int(T['rt_valid'].sum())} of {len(T)}")
    if "error" in S:
        print("runs with read errors:", int(S["error"].notna().sum()))


if __name__ == "__main__":
    main()
