import numpy as np
import pandas as pd

from . import data_utils

MODELS = ["global", "age_sex", "age_sex_rel", "history", "ceiling"]


def history_features(C):
    """What the child had done earlier in the same run, for every trial of C (cohort trials
    sorted by pid, run, trial_n). Only strictly earlier trials are used, never the trial itself.
      prev_y     log RT of the previous trial (NaN if it was missed or outside the valid range)
      prev_miss  1 if the previous trial had no press
      run_mean   mean log RT of the earlier valid trials in the run (NaN if none)
      miss_rate  share of earlier trials in the run with no press"""
    keys = [C["pid"], C["run"]]
    y = np.log(C["rt"].where(C["rt_valid"]))
    ok = y.notna().astype(float)
    miss = (C["n_press"] == 0).astype(float)
    H = pd.DataFrame(index=C.index)
    H["prev_y"] = y.groupby(keys).shift(1)
    H["prev_miss"] = miss.groupby(keys).shift(1).fillna(0.0)
    n_ok = ok.groupby(keys).cumsum() - ok                       # earlier valid trials
    H["run_mean"] = (y.fillna(0.0).groupby(keys).cumsum() - y.fillna(0.0)) / n_ok.where(n_ok > 0)
    n_before = C.groupby(["pid", "run"]).cumcount()             # earlier trials of any kind
    H["miss_rate"] = ((miss.groupby(keys).cumsum() - miss) / n_before.where(n_before > 0)).fillna(0.0)
    return H


def trial_table(T, S):
    """Valid cohort trials with log RT, behavior history, and each child's split and fold."""
    C = T[T["in_cohort"]].sort_values(["pid", "run", "trial_n"]).reset_index(drop=True)
    C = C.join(history_features(C))                             # history needs every trial, so before filtering
    V = C[C["rt_valid"]].copy()
    V["y"] = np.log(V["rt"])
    missing = set(V["pid"]) - set(S["pid"])
    if missing:
        raise ValueError(f"{len(missing)} cohort children are not in splits.csv; rerun 'python main.py splits'")
    return V.merge(S[["pid", "split", "fold"]], on="pid").reset_index(drop=True)


def trait_ceiling(V):
    """Mean log RT of the child's other runs (leave one run out); NaN if there are none.
    Not usable for a new child; it shows how much 'who the child is' already explains."""
    R = V.groupby(["pid", "run"])["y"].agg(rs="sum", rn="count").reset_index()
    R["ts"] = R.groupby("pid")["rs"].transform("sum")
    R["tn"] = R.groupby("pid")["rn"].transform("sum")
    R["ceiling"] = (R["ts"] - R["rs"]) / (R["tn"] - R["rn"]).replace(0, np.nan)
    return V.merge(R[["pid", "run", "ceiling"]], on=["pid", "run"], how="left")["ceiling"].to_numpy()


def _x(V, releases=None, share=None):
    """Design matrix: age, age squared, male; plus one column per release if given.
    A release unseen in training gets the training mix, i.e. the average release effect."""
    cols = [V["age"].to_numpy(float), V["age"].to_numpy(float) ** 2,
            (V["sex"] == "M").to_numpy(float)]
    if releases is None:
        return np.column_stack([np.ones(len(V))] + cols)
    D = np.column_stack([(V["rel"] == r).to_numpy(float) for r in releases])
    D[~V["rel"].isin(releases).to_numpy()] = share
    return np.column_stack(cols + [D])             # the release columns act as the intercept


def _x_history(V, fill):
    """age_sex design plus run, position in the run and the behavior-history columns.
    Missing history gets the training mean plus a flag (mean imputation with indicators)."""
    prev, mean = V["prev_y"].to_numpy(float), V["run_mean"].to_numpy(float)
    cols = [(V["run"] == r).to_numpy(float) for r in (2, 3)]
    cols += [V["trial_n"].to_numpy(float), V["prev_miss"].to_numpy(float), V["miss_rate"].to_numpy(float),
             np.where(np.isnan(prev), fill, prev), np.isnan(prev).astype(float),
             np.where(np.isnan(mean), fill, mean), np.isnan(mean).astype(float)]
    return np.column_stack([_x(V)] + cols)


def fit_predict(train, test):
    """Fit the four trained baselines on train children, predict the test trials."""
    y = train["y"].to_numpy(float)
    out = pd.DataFrame(index=test.index)
    out["global"] = y.mean()
    b = np.linalg.lstsq(_x(train), y, rcond=None)[0]
    out["age_sex"] = _x(test) @ b
    rels = sorted(train["rel"].unique())
    share = np.array([(train["rel"] == r).mean() for r in rels])
    b = np.linalg.lstsq(_x(train, rels, share), y, rcond=None)[0]
    out["age_sex_rel"] = _x(test, rels, share) @ b
    fill = y.mean()
    b = np.linalg.lstsq(_x_history(train, fill), y, rcond=None)[0]
    out["history"] = _x_history(test, fill) @ b
    return out


def run_baselines(T, S):
    """Out-of-fold predictions for CV children (each fold fit on the other folds);
    test children (the held-out release) are predicted from all CV children."""
    V = trial_table(T, S)
    V["ceiling"] = trait_ceiling(V)
    dev, test = V[V["split"] == "cv"], V[V["split"] == "test"]
    parts = [fit_predict(dev[dev["fold"] != k], dev[dev["fold"] == k])
             for k in sorted(dev["fold"].unique())]
    parts.append(fit_predict(dev, test))
    return V[data_utils.PRED_KEYS + ["ceiling"]].join(pd.concat(parts))


def report(P):
    """RMSE and normalized RMSE (RMSE over the SD of log RT; 1.0 = predict the mean)
    per split, on trials that have a ceiling so every model is scored on the same rows."""
    C = P[P["ceiling"].notna()]
    rows = []
    for split, G in C.groupby("split"):
        sd = G["y"].std(ddof=0)
        for m in MODELS:
            rmse = np.sqrt(((G["y"] - G[m]) ** 2).mean())
            rows.append(dict(split=split, model=m, children=G["pid"].nunique(),
                             trials=len(G), rmse=rmse, nrmse=rmse / sd))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("trials without a ceiling (no valid trial in the child's other runs):",
          int(P["ceiling"].isna().sum()))