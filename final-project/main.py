"""Pipeline entry point. Run from final-project/ with the venv active.

    python main.py trials      build trials.csv and run_summary.csv
    python main.py splits      assign cohort children to CV folds and the test release
    python main.py baselines   out-of-fold predictions for the baseline ladder
"""
import argparse

from src import baselines, data_utils


def cmd_trials(args):
    P = data_utils.load_participants()
    T, S = data_utils.build_trials(P)
    data_utils.save_trials(T, S)
    data_utils.report_trials(T, S)


def cmd_splits(args):
    S = data_utils.make_splits(data_utils.load_trials())
    data_utils.check_splits(S)
    data_utils.save_splits(S)
    data_utils.report_splits(S)


def cmd_baselines(args):
    P = baselines.run_baselines(data_utils.load_trials(), data_utils.load_splits())
    data_utils.save_preds("baselines", P)
    baselines.report(P)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("trials", help="build the trials table and run summary").set_defaults(func=cmd_trials)
    sub.add_parser("splits", help="assign cohort children to CV folds and the test release").set_defaults(func=cmd_splits)
    sub.add_parser("baselines", help="out-of-fold predictions for the baseline ladder").set_defaults(func=cmd_baselines)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
