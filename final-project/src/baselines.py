import numpy as np
import pandas as pd

from . import data_utils

MODELS = ["global", "age_sex", "age_sex_rel", "ceiling"]


def trial_table(T, S):
    """Valid cohort trials with log RT, plus each child's split and fold."""
    V = T[T["in_cohort"] & T["rt_valid"]].copy()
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


def fit_predict(train, test):
    """Fit the three trained baselines on train children, predict the test trials."""
    y = train["y"].to_numpy(float)
    out = pd.DataFrame(index=test.index)
    out["global"] = y.mean()
    b = np.linalg.lstsq(_x(train), y, rcond=None)[0]
    out["age_sex"] = _x(test) @ b
    rels = sorted(train["rel"].unique())
    share = np.array([(train["rel"] == r).mean() for r in rels])
    b = np.linalg.lstsq(_x(train, rels, share), y, rcond=None)[0]
    out["age_sex_rel"] = _x(test, rels, share) @ b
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