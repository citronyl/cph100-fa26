"""Pipeline entry point. Run from final-project/ with the venv active.

    python main.py trials      build trials.csv and run_summary.csv
    python main.py splits      assign cohort children to CV folds and the test release
    python main.py baselines   out-of-fold predictions for the baseline ladder
    python main.py evaluate    score a predictions file (default: baselines); --by age_band|sex|rel; --keep pre and/or eeg
    python main.py models      band-power ridge models: eeg and history+eeg, both windows, both normalizations
    python main.py cnn         EEGNet-style CNNs (eeg and history+eeg, both windows and normalizations), one file per seed
    python main.py models --slide | --slide-gbm | --miss   sliding windows (ridge, boosting) and the miss label
    python main.py windows     count presses in each window and how many trials a press-free rule drops; --check reads .bdf headers
"""
import argparse
import json

from src import baselines, config, data_utils, evaluate, models, windows
from src import extra, zoo, shift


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


def cmd_evaluate(args):
    evaluate.HIST = args.vs
    names = args.name or ["baselines"]
    P = data_utils.load_preds(names[0])
    for n in names[1:]:                        # several files are combined: extra model columns joined on the trial keys
        Q = data_utils.load_preds(n)
        keep = [c for c in Q.columns if c not in data_utils.PRED_KEYS]
        # a model column that already exists (the same model from another seed's file) is kept under the file's name
        Q = Q.drop(columns=[c for c in keep if c == "history" and c in P.columns])    # the same baseline copy in every file
        keep = [c for c in keep if c in Q.columns]
        Q = Q.rename(columns={c: f"{c}_{n}" for c in keep if c in P.columns})
        P = P.merge(Q[["pid", "run", "trial_n"] + [c for c in Q.columns if c not in data_utils.PRED_KEYS]],
                    on=["pid", "run", "trial_n"], how="inner", validate="one_to_one")
    R = evaluate.evaluate(P, by=args.by, keep=args.keep, drop_fold=args.drop_fold, only=args.only)
    evaluate.report(R)
    evaluate.save(R, "+".join(names), args.by, args.keep, args.drop_fold)


def cmd_windows(args):
    T = data_utils.load_trials()
    if args.check:
        windows.report_headers(windows.check_headers(T, args.n), T)
        return
    if args.cut:
        windows.cut_segments(T, workers=args.workers, n_runs=args.runs)
        return
    if args.channels:
        for flag, name in ((args.bad_ratio, "BAD_RATIO"), (args.bad_big, "BAD_BIG"),
                           (args.max_bad, "MAX_BAD"), (args.p2p_max, "P2P_MAX")):
            if flag is not None:
                setattr(config, name, flag)       # a one-off override of the config value
        X, I, S = windows.load_segments()
        windows.report_channels(I, S)
        windows.eeg_report(T, I, S)
        return
    F = windows.build_flags(T)
    windows.save_flags(F)
    windows.report_flags(T, F)


def cmd_models(args):
    T, S = data_utils.load_trials(), data_utils.load_splits()
    if args.gbm:
        data_utils.save_preds("gbm", models.run_gbm(T, S))
        return
    if args.slide:
        data_utils.save_preds("slide", models.run_slide(T, S))
        return
    if args.slide_gbm:
        data_utils.save_preds("slidegbm", models.run_slide_gbm(T, S))
        return
    if args.miss:
        data_utils.save_preds("miss", models.run_miss(T, S))
        return
    if args.side:
        models.side_decoding(T, S)
        return
    if args.hist_control:                      # add the history-only ridge control to the existing file
        P = data_utils.load_preds("ridge")
        C = models.hist_control(T, S)
        P = P.drop(columns=[c for c in C.columns if c.startswith("hist_")], errors="ignore")
        data_utils.save_preds("ridge", P.merge(C, on=["pid", "run", "trial_n"], how="left", validate="one_to_one"))
        return
    data_utils.save_preds("ridge", models.run_ridge(T, S))


def cmd_extra(args):
    T, S = data_utils.load_trials(), data_utils.load_splits()
    if args.smoke:
        T, S = extra.smoke_subset(T, S)
    prefix = "smoke_" if args.smoke else ""
    if args.label:
        P = extra.run_label(T, S, args.label)
        data_utils.save_preds(f"{prefix}lab_{args.label}", P)
    elif args.context:
        P = extra.run_context(T, S)
        data_utils.save_preds(f"{prefix}context", P)
    elif args.runlevel:
        extra.run_runlevel(T, S)
    elif args.runlevel_qc:
        Rn, N = extra.run_runlevel_qc(T, S, n_perm=10 if args.smoke else 200)
        Rn.to_csv(config.RESULTS / f"{prefix}runlevel_qc.csv", index=False)
        N.to_csv(config.RESULTS / f"{prefix}runlevel_qc_shuffle.csv", index=False)
    elif args.child_clusters:
        P = data_utils.load_participants()
        extra.child_cluster_test(T, S, P)
    elif args.shift:
        data_utils.save_preds(f"{prefix}shift", shift.run_shift(T, S))



def cmd_zoo(args):
    T, S = data_utils.load_trials(), data_utils.load_splits()
    if args.zoo_probe:
        zoo.probe()
    elif args.zoo_report:
        zoo.report(smoke=args.smoke)
    elif args.zoo_promote:
        zoo.promote()
    elif args.zoo_screen:
        Tsm, Ssm = (extra.smoke_subset(T, S) if args.smoke else (T, S))
        zoo.screen(Tsm, Ssm, archs=args.archs, epochs=args.epochs, seed=args.seed, smoke=args.smoke)
    elif args.zoo_full:
        arch, label, window = args.zoo_full
        P = zoo.run_full(T, S, arch, label, window, seed=args.seed, epochs=args.epochs)
        data_utils.save_preds(f"zoo_{arch}_{label}_{window}", P)


def cmd_cnn(args):
    T, S = data_utils.load_trials(), data_utils.load_splits()
    if args.quick:
        models.run_cnn(T, S, seed=args.first_seed, epochs=args.epochs, quick=True)
        return
    if args.tune:
        models.tune_cnn(T, S, epochs=args.epochs)
        return
    hp = json.loads((config.RESULTS / "cnn_tuned.json").read_text()) if args.tuned else None
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        P = models.run_cnn(T, S, seed=seed, epochs=args.epochs, windows_=args.windows, norms=args.norms,
                           hp=hp, tuned=args.tuned)
        data_utils.save_preds(f"{'cnnt' if args.tuned else 'cnn'}_s{seed}", P)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("trials", help="build the trials table and run summary").set_defaults(func=cmd_trials)
    sub.add_parser("splits", help="assign cohort children to CV folds and the test release").set_defaults(func=cmd_splits)
    sub.add_parser("baselines", help="out-of-fold predictions for the baseline ladder").set_defaults(func=cmd_baselines)
    p = sub.add_parser("evaluate", help="score a predictions file against the baselines")
    p.add_argument("name", nargs="*", default=["baselines"], help="preds_<name>.csv in the results folder; several names are combined")
    p.add_argument("--by", choices=["age_band", "sex", "rel", "age_group"], help="score subgroups of the pooled predictions")
    p.add_argument("--keep", nargs="+", choices=["pre", "eeg"],
                   help="score only trials that pass these rules: pre = press-free pre-target window, "
                        "eeg = usable EEG (needs main.py windows, and --cut for eeg)")
    p.add_argument("--vs", default="history", help="model the vs_hist columns compare against (e.g. hist_pre, the history-only ridge)")
    p.add_argument("--drop-fold", type=int, help="leave this CV fold out of every model's score (the fold used to tune the CNN)")
    p.add_argument("--only", nargs="+", help="score only models whose names start with these (the references stay)")
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("models", help="band-power ridge models on the segments (both windows, both normalizations)")
    p.add_argument("--hist-control", action="store_true", help="only add the history-only ridge control (hist_pre, hist_challenge) to preds_ridge")
    p.add_argument("--gbm", action="store_true", help="gradient boosting on the band-power features (OMP_NUM_THREADS=6 leaves CPU for a CNN); writes preds_gbm")
    p.add_argument("--slide", action="store_true", help="ridge on 0.5 s windows every 0.25 s across the pre period, plus a joint model; writes preds_slide")
    p.add_argument("--slide-gbm", action="store_true", help="gradient boosting on the non-overlapping sliding windows and their change; writes preds_slidegbm")
    p.add_argument("--miss", action="store_true", help="the same models with the label 'no response in the window'; writes preds_miss")
    p.add_argument("--side", action="store_true", help="control: decode the target side from the band power (pre window must be at chance, challenge above)")
    p.set_defaults(func=cmd_models)
    p = sub.add_parser("cnn", help="EEGNet-style CNNs on the windows; one predictions file per seed (cnn_s0, ...)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=0, help="first seed number, so seeds can run in separate processes")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--quick", action="store_true", help="go/no-go: one fit on the challenge window, EEG only, scored on fold 0; saves nothing")
    p.add_argument("--windows", nargs="+", default=["pre", "challenge"], choices=["pre", "challenge", "last1"])
    p.add_argument("--tune", action="store_true", help="one-at-a-time hyperparameter search on the last second before the target (fold 0); writes cnn_tuned.json")
    p.add_argument("--tuned", action="store_true", help="use the settings in cnn_tuned.json; files and models are named cnnt_*")
    p.add_argument("--norms", nargs="+", default=None, choices=["train", "run"])
    p.set_defaults(func=cmd_cnn)
    p = sub.add_parser("windows", help="press counts per window and the trials a press-free rule drops")
    p.add_argument("--check", action="store_true", help="read one .bdf header per cohort run instead (sampling rate, channels, length)")
    p.add_argument("--n", type=int, help="with --check: read a random sample of this many runs")
    p.add_argument("--cut", action="store_true", help="cut every cohort trial's EEG segment (-2.0 to +2.5 s) into one file")
    p.add_argument("--channels", action="store_true", help="bad-channel report and the EEG discard audit from the saved segment statistics (after --cut)")
    p.add_argument("--bad-ratio", type=float, help="with --channels: bad if robust scale exceeds this multiple of the run's median channel")
    p.add_argument("--bad-big", type=float, help="with --channels: bad if more than this share of samples exceed 1000 uV")
    p.add_argument("--max-bad", type=int, help="with --channels: discard runs with more than this many bad channels")
    p.add_argument("--p2p-max", type=float, help="with --channels: discard trials with a good channel above this peak-to-peak (uV)")
    p.add_argument("--workers", type=int, help="with --cut: worker processes (default: every CPU thread)")
    p.add_argument("--runs", type=int, help="with --cut: a test on the first N runs only (writes *_test files)")
    p.set_defaults(func=cmd_windows)
    p = sub.add_parser("extra", help="streak labels, context features and run / child level tests")
    p.add_argument("--label", choices=["cluster", "onset"], help="binary label model for that streak type")
    p.add_argument("--context", action="store_true", help="add EEG from the earlier trials of the same run")
    p.add_argument("--runlevel", action="store_true", help="per-run EEG against run-level behavior, within child")
    p.add_argument("--runlevel-qc", action="store_true", help="run-level EEG against run behavior with recording quality controlled, plus a shuffle control")
    p.add_argument("--child-clusters", action="store_true", help="behavior cluster metrics vs the attention score")
    p.add_argument("--smoke", action="store_true", help="only a few children, writes smoke_* files")
    p.add_argument("--shift", action="store_true", help="age-shift test")
    p.set_defaults(func=cmd_extra)
    p = sub.add_parser("zoo", help="architecture screen")
    p.add_argument("--probe", dest="zoo_probe", action="store_true", help="does every architecture build and run")
    p.add_argument("--screen", dest="zoo_screen", action="store_true", help="one fit per architecture and cell on fold 0")
    p.add_argument("--report", dest="zoo_report", action="store_true", help="pivot of the screen results")
    p.add_argument("--promote", dest="zoo_promote", action="store_true", help="write the architectures that beat the base to zoo_promote.txt")
    p.add_argument("--full", dest="zoo_full", nargs=3, metavar=("ARCH", "LABEL", "WINDOW"), help="full 5-fold+test run")
    p.add_argument("--archs", nargs="+", help="with --screen: which architectures (default: every)")
    p.add_argument("--epochs", type=int, default=12, help="CNN / zoo epochs per fit (default 12)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="with --screen: a few children")
    p.set_defaults(func=cmd_zoo)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()