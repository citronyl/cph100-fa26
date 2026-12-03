"""Age-shift test. Do the behavior-history and EEG models still work on children from another age range?

Children younger than SHIFT_AGE are "young" (5 to 10.99 years), the rest are "old" (11 and over). Every model is
fit on the CV children of one group only and predicts every child of the other group, CV children and the
held-out release alike (the held-out release trains nothing). One column per model holds, for each scored
trial, the prediction of the model trained on the *other* group, so `main.py evaluate` reads the file like any
other and `--by age_group` reports each direction:
    group 5-10   scored on young children, models trained on old children
    group 11+    scored on old children, models trained on young children
Models (the pre-target window, press-free trials with usable EEG, the same trials as Table 2):
    shift_hist_pre            ridge on the history features         (matched control of the ridge)
    shift_eeg_pre_run         ridge on band power, EEG only
    shift_gbm_hist_pre        boosting on the history features      (matched control of the boosting)
    shift_gbm_eeg_pre         boosting on band power, EEG only
    shift_gbm_histeeg_pre     boosting on history plus band power
The all-ages versions (hist_pre, eeg_pre_run, gbm_*) are already in preds_ridge and preds_gbm, so scoring the
three files together puts each shifted model next to the same model trained on all ages, on the same trials.
The CNN is not run (too slow to refit).

    python main.py extra --shift [--smoke]
    python main.py evaluate shift ridge gbm --by age_group --keep pre eeg --vs hist_pre \
        --only shift_ eeg_pre_run hist_pre gbm_hist_pre gbm_eeg_pre gbm_histeeg_pre
"""
import numpy as np
import pandas as pd

from . import baselines, config, data_utils, models, windows

SHIFT_AGE = 11            # same edge as an evaluate.AGE_BANDS edge, so --by age_band lines up with the groups
NAMES = ["shift_hist_pre", "shift_eeg_pre_run", "shift_gbm_hist_pre", "shift_gbm_eeg_pre", "shift_gbm_histeeg_pre"]


def run_shift(T, S, norm="run", seed=0, max_iter=300):
    V = baselines.trial_table(T, S)
    _, idx_path, _ = windows._paths()
    I = pd.read_csv(idx_path)
    keys = ["pid", "run", "trial_n"]
    V = V.merge(I[keys + ["row"]], on=keys, how="left", validate="one_to_one")
    V = V.merge(windows.load_flags()[windows.KEYS + ["keep_pre"]], on=windows.KEYS, how="left")
    V = V.merge(windows.load_eeg_flags()[windows.KEYS + ["keep_eeg"]], on=windows.KEYS, how="left")
    if V[["row", "keep_pre", "keep_eeg"]].isna().any().any():
        raise ValueError("some trials have no segment or flags; rerun main.py windows and windows --cut")

    use = (V["keep_eeg"] & V["keep_pre"]).to_numpy()              # the trials every pre-window model is scored on
    cv = (V["split"] == "cv").to_numpy()
    folds = V["fold"].to_numpy()
    y = V["y"].to_numpy(float)
    young = (V["age"] < SHIFT_AGE).to_numpy()
    dev_rows = V.loc[cv & use, "row"].to_numpy()
    F = np.asarray(models.band_features("pre", norm, I, dev_rows))[V["row"].to_numpy()]
    pred = {n: np.full(len(V), np.nan) for n in NAMES}

    for src_young in (True, False):
        trn = cv & use & (young == src_young)                    # CV children of the source group only
        tst = use & (young != src_young)                         # every child of the other group (CV and test)
        label = "young -> old" if src_young else "old -> young"
        print(f"{label}: train {V.loc[trn, 'pid'].nunique()} children, {int(trn.sum())} trials; "
              f"score {V.loc[tst, 'pid'].nunique()} children, {int(tst.sum())} trials")
        if 0 not in set(folds[trn]):
            raise ValueError("the training group has no children in CV fold 0 (the early-stopping fold)")
        H = baselines._x_history(V, y[trn].mean())[:, 1:].astype(np.float32)    # imputation constant from training only

        pred["shift_hist_pre"][tst] = models.fit_ridge(H[trn], y[trn], folds[trn])[0](H[tst])
        pred["shift_eeg_pre_run"][tst] = models.fit_ridge(F[trn], y[trn], folds[trn])[0](F[tst])

        tr = np.where(trn & (folds != 0))[0]                     # same rule as run_gbm: fold 0 picks the number of trees
        va = np.where(trn & (folds == 0))[0]
        te = np.where(tst)[0]
        for name, X in (("shift_gbm_hist_pre", H), ("shift_gbm_eeg_pre", F), ("shift_gbm_histeeg_pre", np.hstack([H, F]))):
            p, n_trees, err = models.gbm_fit_predict(X, y, tr, va, te, max_iter, seed)
            pred[name][te] = p
            print(f"  {label}, {name}: {n_trees} trees of {max_iter}, validation MSE {err:.4f}")

    P = V[data_utils.PRED_KEYS].copy()
    for n in NAMES:
        P[n] = pred[n]
    missing = P.loc[use, NAMES].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{int(missing)} scored trials have no shifted prediction")
    print(f"{int(use.sum())} scored trials, every one predicted by a model trained on the other age group")
    return P
