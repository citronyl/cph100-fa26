"""Window geometry and leakage flags, read from the events files only (no EEG is opened).

For every target this counts the button presses of any kind that fall inside each
window, so we can see how many windows a "drop every window with a press" rule removes.
"""
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config, data_utils
from .evaluate import AGE_BANDS

FLAGS_FILE = config.PROCESSED / "window_flags.csv"
HEADERS_FILE = config.PROCESSED / "header_check.csv"
EEG_FLAGS_FILE = config.PROCESSED / "eeg_flags.csv"
KEYS = ["rel", "pid", "run", "trial_n"]


def press_counts(t_on, p_on, lo, hi):
    """Presses in [t + lo, t + hi) for each target onset t (p_on must be sorted)."""
    return (np.searchsorted(p_on, t_on + hi, side="left")
            - np.searchsorted(p_on, t_on + lo, side="left"))


def run_flags(ev):
    """One row per target of one run: press counts per window, plus geometry flags."""
    tgt = ev.loc[ev[data_utils.MARKER].isin(data_utils.TARGETS), "onset"].to_numpy()
    prs = np.sort(ev.loc[ev[data_utils.MARKER].isin(data_utils.PRESSES), "onset"].to_numpy())

    F = pd.DataFrame({"trial_n": np.arange(len(tgt)), "target_onset": tgt})
    # end of the previous trial's target plus its feedback; the next target's onset
    prev_end = np.r_[-np.inf, tgt[:-1] + config.TARGET_S + config.FEEDBACK_S]
    next_on = np.r_[tgt[1:], np.inf]
    for name, (lo, hi) in config.WINDOWS.items():
        F[f"n_press_{name}"] = press_counts(tgt, prs, lo, hi)
        F[f"early_{name}"] = tgt + lo < 0                                  # starts before the recording
        F[f"stim_{name}"] = (tgt + lo < prev_end) | (tgt + hi > next_on)   # touches another trial's stimulus or feedback
        F[f"keep_{name}"] = (F[f"n_press_{name}"] == 0) & ~F[f"early_{name}"] & ~F[f"stim_{name}"]
    return F


def build_flags(T):
    """Flags for every run in the trial table. Raises if an events file no longer
    matches trials.csv (same number of targets, same onsets)."""
    out = []
    for (rel, pid, run), G in T.groupby(["rel", "pid", "run"], sort=False):
        F = run_flags(data_utils.read_events(data_utils.run_paths(rel, pid, run)[1]))
        G = G.sort_values("trial_n")
        if len(F) != len(G) or not np.allclose(F["target_onset"], G["target_onset"]):
            raise ValueError(f"events and trials.csv disagree for {pid} run {run}; rerun main.py trials")
        out.append(F.drop(columns="target_onset").assign(rel=rel, pid=pid, run=run))
    F = pd.concat(out, ignore_index=True)
    return F[KEYS + [c for c in F.columns if c not in KEYS]]


def save_flags(F):
    data_utils._write(F, FLAGS_FILE)


def load_flags():
    return pd.read_csv(FLAGS_FILE)


def _pct(x):
    return f"{100 * x:.1f}%"


def report_selection(S):
    """Is a press in the pre-target window a trait of fast children or a state within a child?
    Only trials whose window fits the recording and touches no other stimulus are used, so the
    comparison is press versus no press (not mixed with the other drop reasons).
    S = scoring set with columns pid, rt, n_press_pre, early_pre, stim_pre."""
    S = S[~S["early_pre"] & ~S["stim_pre"]].copy()
    S["log_rt"] = np.log(S["rt"])
    S["pressed"] = S["n_press_pre"] > 0
    print(f"\npresses in the pre-target window and the RT that follows "
          f"({len(S)} scoring trials whose window fits the recording):")
    print(S.groupby(S["n_press_pre"].clip(upper=3))["rt"]
           .agg(trials="size", median="median", share_under_0_5s=lambda s: (s < 0.5).mean())
           .round(3).to_string())

    g = S.groupby(["pid", "pressed"])["log_rt"].agg(["mean", "size"]).unstack("pressed")
    ok = (g[("size", False)] >= 3) & (g[("size", True)] >= 3)
    d = (g[("mean", True)] - g[("mean", False)])[ok].to_numpy()
    rng = np.random.default_rng(config.SEED)
    boot = d[rng.integers(0, len(d), (1000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nwithin the same child, mean log RT after a press minus after no press "
          f"({len(d)} children with at least 3 trials in each group):")
    print(f"  {d.mean():+.3f} (95% CI over children {lo:+.3f} to {hi:+.3f}); "
          f"faster after a press in {100 * (d < 0).mean():.0f}% of children")


def report_flags(T, F):
    """How many windows each rule removes. Scoring set = cohort children, valid RT."""
    M = T.merge(F, on=KEYS, how="left", validate="one_to_one")
    assert M["n_press_pre"].notna().all(), "some trials have no flags; rerun main.py windows"
    C = M[M["in_cohort"]]
    S = C[C["rt_valid"]].copy()
    S["age_band"] = pd.cut(S["age"], AGE_BANDS, right=False).astype(str)
    print(f"cohort trials {len(C)}, scoring set (cohort, valid RT) {len(S)}\n")

    for name, (lo, hi) in config.WINDOWS.items():
        n = len(S)
        kept = int(S[f"keep_{name}"].sum())
        print(f"window '{name}' [{lo:+.1f}, {hi:+.1f}] s from the target")
        if name == "pre":      # the press-free rule applies to the pre-target window only
            print(f"  kept {kept} of {n}; dropped {n - kept} ({_pct(1 - kept / n)})")
        print(f"  with a press: {int((S[f'n_press_{name}'] > 0).sum())}, "
              f"starts before recording: {int(S[f'early_{name}'].sum())}, "
              f"touches another stimulus or feedback: {int(S[f'stim_{name}'].sum())}")
        print("  presses in window (0, 1, 2, 3+):",
              [int((S[f"n_press_{name}"].clip(upper=3) == k).sum()) for k in range(4)])
    own_fb = max(0.0, min(config.WINDOWS["challenge"][1], config.TARGET_S + config.FEEDBACK_S) - config.TARGET_S)
    print(f"\nchallenge window overlaps this trial's own feedback face by {own_fb:.1f} s")

    # does the pre-target rule change who is left? (scoring set, kept vs dropped)
    S["kept"] = S["keep_pre"]
    print("\npre-target rule, dropped share by release:")
    print((1 - S.groupby("rel")["kept"].mean()).mul(100).round(1).to_string())
    print("by age band:")
    print((1 - S.groupby("age_band")["kept"].mean()).mul(100).round(1).to_string())
    print("by sex:")
    print((1 - S.groupby("sex")["kept"].mean()).mul(100).round(1).to_string())
    print("\nmedian RT (s) and mean log RT, kept vs dropped:")
    print(S.groupby("kept")["rt"].agg(["size", "median"]).round(3).to_string())
    print(S.assign(log_rt=np.log(S["rt"])).groupby("kept")["log_rt"].mean().round(3).to_string())
    print("miss rate over all cohort trials, kept vs dropped (pre-target rule):")
    print(C.groupby(C["keep_pre"])["rt"].apply(lambda s: s.isna().mean()).mul(100).round(1).to_string())

    report_selection(S)

    # what the rule leaves per child
    per = S.groupby("pid")["kept"].sum()
    print(f"\nkept scoring trials per child: median {per.median():.0f}, "
          f"10th percentile {per.quantile(.1):.0f}, minimum {int(per.min())}")
    print(f"children left with 0 kept trials: {int((per == 0).sum())} of {len(per)}; "
          f"with fewer than 10: {int((per < 10).sum())}")
    runs = S[S["kept"]].groupby("pid")["run"].nunique().reindex(per.index).fillna(0)
    print(f"children with kept trials in at least 2 runs: {int((runs >= 2).sum())} of {len(per)}")


# ------------------------------------------------------------ header check

def check_headers(T, n=None):
    """Read the header of one .bdf per cohort run (no signal is loaded) and record sampling
    rate, channel count, a checksum of the channel names, and the recording length."""
    import mne
    R = (T[T["in_cohort"]].groupby(["rel", "pid", "run"], sort=False)["target_onset"]
         .agg(first_target="first", last_target="last", n_targets="size").reset_index())
    if n:
        R = R.sample(min(n, len(R)), random_state=config.SEED)
    rows = []
    for r in tqdm(R.itertuples(index=False), total=len(R), desc="headers"):
        row = dict(rel=r.rel, pid=r.pid, run=r.run, first_target=r.first_target,
                   last_target=r.last_target, n_targets=r.n_targets)
        try:
            raw = mne.io.read_raw_bdf(data_utils.run_paths(r.rel, r.pid, r.run)[0],
                                      preload=False, verbose="ERROR")
            row.update(sfreq=raw.info["sfreq"], n_ch=len(raw.ch_names),
                       ch_sum=zlib.crc32(",".join(raw.ch_names).encode()),
                       dur=raw.n_times / raw.info["sfreq"])
        except Exception as e:                       # a bad file is a finding, not a crash
            row["error"] = f"{type(e).__name__}: {str(e)[:80]}"
        rows.append(row)
    H = pd.DataFrame(rows)
    data_utils._write(H, HEADERS_FILE)
    return H


def report_headers(H, T):
    """What the headers say, and how many scoring trials the planned segment would not fit."""
    print(f"\nheaders read: {len(H)} runs")
    if "error" in H:
        bad = H[H["error"].notna()]
        print(f"could not be read: {len(bad)}")
        if len(bad):
            print(bad[["rel", "pid", "run", "error"]].head(10).to_string(index=False))
    else:
        H = H.assign(error=np.nan)
    ok = H[H["error"].isna()]
    print("sampling rate (Hz):", ok["sfreq"].value_counts().to_dict())
    print("channels per file:", ok["n_ch"].value_counts().to_dict())
    print(f"distinct channel-name lists: {ok['ch_sum'].nunique()}")
    print("recording length (s): min {:.0f}, median {:.0f}, max {:.0f}".format(
        ok["dur"].min(), ok["dur"].median(), ok["dur"].max()))
    print("time of the first target (s): min {:.1f}, 5th percentile {:.1f}, median {:.1f}".format(
        ok["first_target"].min(), ok["first_target"].quantile(.05), ok["first_target"].median()))
    print("last target + 2.5 s minus recording length (s), largest values:",
          (ok["last_target"] + config.SEG_S[1] - ok["dur"]).nlargest(3).round(1).tolist())

    M = T.merge(ok[["rel", "pid", "run", "dur"]], on=["rel", "pid", "run"], how="inner")
    S = M[M["in_cohort"] & M["rt_valid"]]
    before = (S["target_onset"] + config.SEG_S[0] < 0)
    after = (S["target_onset"] + config.SEG_S[1] > S["dur"])
    print(f"\nscoring trials with a header read: {len(S)}")
    print(f"segment starts before the recording: {int(before.sum())}; "
          f"ends after it: {int(after.sum())}; either: {int((before | after).sum())}")
    print("(this checks onsets against the file length only; it does not prove the event "
          "clock and the EEG clock start together)")


# ------------------------------------------------------------- segments
# One file holds every cohort trial's segment (-2.0 to +2.5 s around the target) in raw microvolts
# as float16 (volts, about 1e-5, would underflow in float16). Rows follow the index table.
# Normalization is NOT baked in. Per-run, per-channel statistics are stored beside the segments
# (mean, std, and robust median, scale and share of huge samples), so a model can use either option
# in config.NORMS and mask bad channels without recutting.



def _paths(test=False):
    suf = "_test" if test else ""
    return (config.PROCESSED / f"segments{suf}.f16", config.PROCESSED / f"segment_index{suf}.csv",
            config.PROCESSED / f"run_stats{suf}.npz")


def _cut_run(job):
    """Worker: read one run, write its trials' segments into the shared memmap, return QC."""
    rel, pid, run, rows, onsets, path, n_rows = job
    import mne
    out = dict(rel=rel, pid=pid, run=run, rows=rows)
    try:
        raw = mne.io.read_raw_bdf(data_utils.run_paths(rel, pid, run)[0], preload=False, verbose="ERROR")
        assert raw.info["sfreq"] == config.SFREQ and len(raw.ch_names) == config.N_CH, "unexpected sampling rate or channels"
        D = raw.get_data().astype(np.float32) * 1e6            # volts to microvolts
        out["mean"], out["std"] = D.mean(1), D.std(1)
        sub = D[:, ::5]                                         # every 5th sample is enough for robust statistics
        med = np.median(sub, axis=1)
        out["med"] = med
        out["rstd"] = 1.4826 * np.median(np.abs(sub - med[:, None]), axis=1)
        out["frac_big"] = (np.abs(sub) > config.BIG_UV).mean(1)
        X = np.memmap(path, dtype=np.float16, mode="r+", shape=(n_rows, config.N_CH, config.N_SAMPLES))
        qc = []
        for row, t in zip(rows, onsets):
            a = int(round((t + config.SEG_S[0]) * config.SFREQ))
            if a < 0 or a + config.N_SAMPLES > D.shape[1]:
                qc.append((row, False, np.nan, np.nan, 0, 0))   # segment does not fit; row stays zero
                continue
            seg = D[:, a:a + config.N_SAMPLES]
            ptp = seg.max(1) - seg.min(1)
            n_clip = int((np.abs(seg) > config.CLIP_UV).sum())
            X[row] = np.clip(np.nan_to_num(seg), -config.CLIP_UV, config.CLIP_UV).astype(np.float16)
            qc.append((row, True, float(ptp.max()), float(np.median(ptp)), int((ptp == 0).sum()), n_clip))
        X.flush()
        out["qc"] = qc
    except Exception as e:                                       # a bad run is reported, not fatal
        out["error"] = f"{type(e).__name__}: {str(e)[:100]}"
    return out


STAT_KEYS = ("mean", "std", "med", "rstd", "frac_big")


def cut_segments(T, workers=None, n_runs=None):
    """Cut every cohort trial's segment, one run per worker. n_runs: a small test on the first runs."""
    C = T[T["in_cohort"]].sort_values(["rel", "pid", "run", "trial_n"]).reset_index(drop=True)
    if n_runs:
        keep = C.drop_duplicates(["rel", "pid", "run"]).head(n_runs)[["rel", "pid", "run"]]
        C = C.merge(keep, on=["rel", "pid", "run"]).reset_index(drop=True)
    C["row"] = np.arange(len(C))
    seg_path, idx_path, stats_path = _paths(bool(n_runs))
    seg_path.parent.mkdir(parents=True, exist_ok=True)
    X = np.memmap(seg_path, dtype=np.float16, mode="w+", shape=(len(C), config.N_CH, config.N_SAMPLES))
    del X
    print(f"{len(C)} trials, {C.groupby(['rel', 'pid', 'run']).ngroups} runs, "
          f"{len(C) * config.N_CH * config.N_SAMPLES * 2 / 1e9:.1f} GB -> {seg_path}")

    jobs = [(rel, pid, run, G["row"].to_numpy(), G["target_onset"].to_numpy(), seg_path, len(C))
            for (rel, pid, run), G in C.groupby(["rel", "pid", "run"], sort=False)]
    workers = workers or (os.cpu_count() or 1)
    qc, stats, errors = [], {}, []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(_cut_run, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="runs"):
            r = f.result()
            if "error" in r:
                errors.append((r["rel"], r["pid"], r["run"], r["error"]))
                continue
            stats[(r["rel"], r["pid"], r["run"])] = {k: r[k] for k in STAT_KEYS}
            qc += r["qc"]
    Q = pd.DataFrame(qc, columns=["row", "ok", "p2p_max", "p2p_med", "n_flat", "n_clip"])
    I = C.merge(Q, on="row", how="left")
    I["ok"] = I["ok"].fillna(False).astype(bool)
    keys = sorted(stats)
    run_ix = {k: i for i, k in enumerate(keys)}
    I["run_ix"] = [run_ix.get((a, b, c), -1) for a, b, c in zip(I["rel"], I["pid"], I["run"])]
    data_utils._write(I[["row", "rel", "pid", "run", "trial_n", "run_ix", "ok", "p2p_max", "p2p_med", "n_flat", "n_clip"]], idx_path)
    np.savez(stats_path, **{k: np.stack([stats[key][k] for key in keys]) for k in STAT_KEYS})
    dt = time.perf_counter() - t0
    print(f"\n{len(jobs)} runs in {dt:.0f} s with {workers} workers")
    report_segments(I, errors)
    S = dict(np.load(stats_path))
    report_channels(I, S)
    eeg_report(T, I, S, test=bool(n_runs))
    return I


def report_segments(I, errors):
    print(f"\nsegments written: {int(I['ok'].sum())} of {len(I)} trials")
    print(f"runs that failed: {len(errors)}")
    for e in errors[:10]:
        print("  ", e)
    print(f"trials whose segment did not fit: {int((~I['ok']).sum())}")
    ok = I[I["ok"]]
    print("worst-channel peak-to-peak (uV): median {:.0f}, 95th percentile {:.0f}, "
          "99th {:.0f}, max {:.0f}".format(ok["p2p_max"].median(), *ok["p2p_max"].quantile([.95, .99]), ok["p2p_max"].max()))
    print("typical-channel peak-to-peak (uV, median over channels): median {:.0f}, 95th percentile {:.0f}".format(
        ok["p2p_med"].median(), ok["p2p_med"].quantile(.95)))
    print(f"trials with values clipped at the float16 limit: {int((ok['n_clip'] > 0).sum())}")


def bad_channels(S, ratio=None, big=None):
    """(runs, channels) boolean: True where a channel is unusable in that run (flat, far noisier than the
    run's typical channel, or full of huge samples). The always-flat reference channel is not counted: it
    is zeros by construction and stays zero after normalization. Computed from the stored statistics, so
    the rule can change without recutting."""
    ratio = config.BAD_RATIO if ratio is None else ratio
    big = config.BAD_BIG if big is None else big
    ref = np.median(S["rstd"], axis=1, keepdims=True)
    bad = (S["rstd"] == 0) | (S["rstd"] > ratio * ref)
    if big is not None:
        bad |= S["frac_big"] > big
    bad[:, np.where((S["rstd"] == 0).mean(0) > .99)[0]] = False
    return bad


def report_channels(I, S):
    """How many channels are bad per run, which ones, and whether that explains the huge trials."""
    bad = bad_channels(S)
    always = np.where((S["rstd"] == 0).mean(0) > .99)[0]
    nb = bad.copy(); nb[:, always] = False                       # the always-flat reference is not a defect
    per_run = nb.sum(1)
    print(f"\nchannels flat in over 99% of runs (reference): {always.tolist()}")
    print(f"runs with at least one bad channel: {int((per_run > 0).sum())} of {len(per_run)} "
          f"({100 * (per_run > 0).mean():.1f}%)")
    print("bad channels per run (0, 1, 2, 3 to 5, 6+):",
          [int((per_run == 0).sum()), int((per_run == 1).sum()), int((per_run == 2).sum()),
           int(((per_run >= 3) & (per_run <= 5)).sum()), int((per_run >= 6).sum())])
    top = np.argsort(-nb.mean(0))[:10]
    print("channels most often bad:", top.tolist(), (nb.mean(0)[top]).round(3).tolist())
    ok = I[I["ok"]].copy()
    ok["run_bad"] = per_run[ok["run_ix"].to_numpy()] > 0
    ok["huge"] = ok["p2p_max"] > 5000
    print("\ntrials with a channel over 5000 uV peak-to-peak:")
    print(ok.groupby("run_bad")["huge"].agg(trials="size", share="mean").round(3).rename(
        index={False: "run has no bad channel", True: "run has a bad channel"}).to_string())
    print("share of runs with a bad channel, by release:")
    R = I.drop_duplicates("run_ix").assign(nbad=lambda d: per_run[d["run_ix"].to_numpy()] > 0)
    print(R.groupby("rel")["nbad"].mean().round(3).to_string())
    report_thresholds(S)


def trial_ptp(test=False):
    """Peak-to-peak (uV) of every channel in every trial, (trials, channels), read from the segment file
    once and cached. Rows without a segment are zero."""
    seg_path, idx_path, _ = _paths(test)
    cache = seg_path.with_name("trial_ptp_test.npy" if test else "trial_ptp.npy")
    if cache.exists():
        return np.load(cache)
    n = len(pd.read_csv(idx_path, usecols=["row"]))
    X = np.memmap(seg_path, dtype=np.float16, mode="r", shape=(n, config.N_CH, config.N_SAMPLES))
    out = np.zeros((n, config.N_CH), np.float32)
    for a in tqdm(range(0, n, 2000), desc="peak-to-peak"):
        A = np.asarray(X[a:a + 2000], dtype=np.float32)
        out[a:a + 2000] = A.max(2) - A.min(2)
    np.save(cache, out)
    return out


def eeg_flags(I, S, ptp):
    """Per cohort trial: is its EEG usable? A channel is masked in a trial if it is bad in the run
    (bad_channels) or swings above P2P_MAX peak-to-peak in that trial; masked channels are filled at model
    time. The trial is discarded if there is no segment, fewer than MIN_GOOD channels remain, or its run has
    more than MAX_BAD bad channels (when MAX_BAD is set)."""
    bad = bad_channels(S)
    rix = I["run_ix"].clip(lower=0).to_numpy()
    masked = bad[rix] | (ptp > config.P2P_MAX)
    n_ref = int(((S["rstd"] == 0).mean(0) > .99).sum())        # the always-flat reference, not counted as a channel
    F = I[["rel", "pid", "run", "trial_n"]].copy()
    F["has_segment"] = I["ok"].to_numpy()
    F["n_bad_run"] = bad.sum(1)[rix]
    F["n_masked"] = masked.sum(1)
    F["few_good"] = (config.N_CH - n_ref - F["n_masked"]) < config.MIN_GOOD
    F["bad_run"] = (F["n_bad_run"] > config.MAX_BAD) if config.MAX_BAD is not None else False
    F["keep_eeg"] = F["has_segment"] & ~F["few_good"] & ~F["bad_run"]
    return F


def load_eeg_flags():
    return pd.read_csv(EEG_FLAGS_FILE)


def report_thresholds(S):
    """How the bad-channel rule behaves at other thresholds, so they can be set from data, and what the
    flagged channels look like."""
    rstd = S["rstd"]
    ref_ch = np.where((rstd == 0).mean(0) > .99)[0]
    keep = np.setdiff1d(np.arange(rstd.shape[1]), ref_ch)
    R = rstd[:, keep]
    med = np.median(R, axis=1)
    print(f"\nruns where the median channel is flat (more than half of the channels have zero robust scale): "
          f"{int((med == 0).sum())} of {len(med)}")
    ok = med > 0
    ratio = R[ok] / med[ok, None]
    print(f"median channel robust scale (runs with a non-flat median channel): {np.median(med[ok]):.1f} uV")
    print("channel robust scale divided by the run's median channel, percentiles 50/75/90/95/99:",
          np.percentile(ratio, [50, 75, 90, 95, 99]).round(1).tolist())
    print("runs with at least one channel flagged by each criterion alone:")
    for r in (3, 5, 10, 20, 50):
        print(f"  robust scale over {r}x the median channel: {100 * (ratio > r).any(1).mean():.1f}% of those runs")
    for b in (0.005, 0.02, 0.1, 0.3):
        print(f"  more than {100 * b:g}% of samples above {config.BIG_UV} uV: {100 * (S['frac_big'][:, keep] > b).any(1).mean():.1f}% of runs")
    print(f"  flat (zero robust scale, other than the reference): {100 * (R == 0).any(1).mean():.1f}% of runs")

    flat = R == 0
    fb, sd, mu = S["frac_big"][:, keep][flat], S["std"][:, keep][flat], S["med"][:, keep][flat]
    print(f"\nflat channel-runs: {int(flat.sum())} (per run: median {np.median(flat.sum(1)):.0f}, 90th percentile {np.percentile(flat.sum(1), 90):.0f})")
    if flat.sum():
        print(f"  constant for the whole run (overall std 0): {100 * (sd == 0).mean():.1f}%; "
              f"stuck at a huge value (over {config.BIG_UV} uV for more than half the samples): {100 * (fb > .5).mean():.1f}%; "
              f"centre near zero (|median| under 1 uV): {100 * (np.abs(mu) < 1).mean():.1f}%")
        print("  overall std (uV) of the flat channels, percentiles 10/50/90:", np.percentile(sd, [10, 50, 90]).round(1).tolist())
    big_share = config.BAD_BIG or 0.02
    big = (S["frac_big"][:, keep] > big_share) & ~flat
    print(f"non-flat channel-runs with more than {100 * big_share:g}% huge samples: {int(big.sum())}; their robust scale (uV), "
          f"percentiles 10/50/90:", np.percentile(R[big], [10, 50, 90]).round(0).tolist() if big.any() else None)
    nb = bad_channels(S).sum(1)
    print(f"with the current run-level thresholds (ratio {config.BAD_RATIO}, big {config.BAD_BIG}), runs kept if up to k bad channels are tolerated:")
    print("  " + ", ".join(f"k={k}: {100 * (nb <= k).mean():.1f}%" for k in (0, 2, 5, 10, 15, 20, 30)))


def eeg_report(T, I, S, test=False):
    """Write the EEG flags and audit what discarding those trials does to the sample (is the loss random?)."""
    F = eeg_flags(I, S, trial_ptp(test))
    data_utils._write(F, EEG_FLAGS_FILE.with_name("eeg_flags_test.csv") if test else EEG_FLAGS_FILE)
    M = T.merge(F, on=KEYS, how="inner", validate="one_to_one")
    if EEG_FLAGS_FILE.parent.joinpath("window_flags.csv").exists():
        M = M.merge(load_flags()[KEYS + ["keep_pre"]], on=KEYS, how="left")
    else:
        M["keep_pre"] = True
    S_ = M[M["in_cohort"] & M["rt_valid"]].copy()
    S_["age_band"] = pd.cut(S_["age"], AGE_BANDS, right=False).astype(str)
    n = len(S_)
    print(f"\nEEG rule: a channel is masked in a trial if bad in its run or above {config.P2P_MAX} uV peak-to-peak in the trial; "
          f"a trial is discarded with fewer than {config.MIN_GOOD} unmasked channels (runs with more than {config.MAX_BAD} bad channels: "
          f"discarded unless None)")
    print(f"scoring trials {n}: no segment {int((~S_['has_segment']).sum())}, fewer than {config.MIN_GOOD} unmasked channels "
          f"{int(S_['few_good'].sum())}, bad run {int(S_['bad_run'].sum())}; "
          f"EEG-discarded in total {int((~S_['keep_eeg']).sum())} ({_pct(1 - S_['keep_eeg'].mean())})")
    k = S_.loc[S_["keep_eeg"], "n_masked"]
    print(f"kept trials with at least one masked channel to fill: {int((k > 0).sum())}; masked channels per kept trial: "
          f"median {k.median():.0f}, 90th percentile {k.quantile(.9):.0f}, maximum {int(k.max())}")
    both = S_["keep_eeg"] & S_["keep_pre"]
    print(f"kept after the press-free rule and the EEG rule: {int(both.sum())} of {n} ({_pct(both.mean())})")

    S_["kept"] = S_["keep_eeg"]
    for label, col in (("release", "rel"), ("age band", "age_band"), ("sex", "sex")):
        print(f"EEG-discarded share by {label}:")
        print((1 - S_.groupby(col)["kept"].mean()).mul(100).round(1).to_string())
    P = S_[S_["keep_pre"]]                                       # compare inside the press-free set
    print("\nmedian RT (s) and mean log RT, EEG-discarded vs kept (press-free trials):")
    print(P.groupby("kept")["rt"].agg(["size", "median"]).round(3).to_string())
    print(P.assign(log_rt=np.log(P["rt"])).groupby("kept")["log_rt"].mean().round(3).to_string())
    C = M[M["in_cohort"] & M["keep_pre"]]
    print("miss rate over cohort trials, EEG-discarded vs kept (%):")
    print(C.groupby("keep_eeg")["rt"].apply(lambda s: s.isna().mean()).mul(100).round(1).to_string())

    g = P.assign(log_rt=np.log(P["rt"])).groupby(["pid", "kept"])["log_rt"].agg(["mean", "size"]).unstack("kept")
    if ("size", False) in g and ("size", True) in g:
        ok = (g[("size", False)] >= 3) & (g[("size", True)] >= 3)
        dlt = (g[("mean", False)] - g[("mean", True)])[ok].to_numpy()
        if len(dlt):
            rng = np.random.default_rng(config.SEED)
            lo, hi = np.percentile(dlt[rng.integers(0, len(dlt), (1000, len(dlt)))].mean(axis=1), [2.5, 97.5])
            print(f"within the same child, mean log RT of EEG-discarded minus kept trials: {dlt.mean():+.3f} "
                  f"(95% CI over children {lo:+.3f} to {hi:+.3f}; {len(dlt)} children)")
    per = S_[both].groupby("pid").size().reindex(S_["pid"].unique()).fillna(0)
    runs = S_[both].groupby("pid")["run"].nunique().reindex(per.index).fillna(0)
    print(f"\nkept trials per child (both rules): median {per.median():.0f}, 10th percentile {per.quantile(.1):.0f}, "
          f"minimum {int(per.min())}")
    print(f"children with 0 kept trials: {int((per == 0).sum())} of {len(per)}; with fewer than 10: {int((per < 10).sum())}; "
          f"with kept trials in at least 2 runs: {int((runs >= 2).sum())}")


def load_segments(test=False):
    """Read-only memmap of all segments, the index table, and the per-run channel statistics."""
    seg_path, idx_path, stats_path = _paths(test)
    I = pd.read_csv(idx_path)
    X = np.memmap(seg_path, dtype=np.float16, mode="r", shape=(len(I), config.N_CH, config.N_SAMPLES))
    return X, I, dict(np.load(stats_path))


def train_stats(X, rows, n=1500, seed=None):
    """Robust channel centre and scale (uV) from a random sample of training trials (median and
    1.4826 x MAD), so bad channels and artifacts do not set the scale: for the 'train' option."""
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    pick = np.sort(rng.choice(rows, min(n, len(rows)), replace=False))
    A = np.asarray(X[pick], dtype=np.float32).transpose(1, 0, 2).reshape(config.N_CH, -1)
    med = np.median(A, axis=1)
    return med, 1.4826 * np.median(np.abs(A - med[:, None]), axis=1)


def normalize(xb, run_ix, how, tr_stats=None, S=None, bad=None, fill="mean", ptp=None):
    """xb: (batch, channels, samples) float32. how='train': training-children statistics; how='run':
    this run's own channel median and robust scale (label-free). Both use the same robust centre and
    scale, so the only difference is whose statistics they are.
    bad: (runs, channels) mask from bad_channels(); ptp: the batch's rows of trial_ptp(), so a channel that
    swings above P2P_MAX in this trial is masked too. Masked channels are replaced after normalizing:
    fill='mean' with the average of the run's good channels at each time sample (a plausible signal, and
    no log(0) in band power); fill='zero' with zeros, which in normalized units is the channel's own
    centre. A filled channel carries no information of its own."""
    floor = 1e-6                                   # a flat channel (scale 0) becomes zeros, not NaN
    if how == "train":
        m, s = tr_stats
        z = (xb - m[None, :, None]) / np.maximum(s, floor)[None, :, None]
    elif how == "run":
        z = (xb - S["med"][run_ix][:, :, None]) / np.maximum(S["rstd"][run_ix], floor)[:, :, None]
    else:
        raise ValueError(f"how must be one of {config.NORMS}")
    if bad is not None:
        b = bad[run_ix]                            # (batch, channels)
        if ptp is not None:
            b = b | (ptp > config.P2P_MAX)
        if fill == "mean":
            good = (~b & (xb.std(2) > 0)).astype(np.float32)   # the flat reference is not a signal to average
            avg = (z * good[:, :, None]).sum(1) / np.maximum(good.sum(1), 1)[:, None]   # (batch, samples)
            z = np.where(b[:, :, None], avg[:, None, :], z)
        elif fill == "zero":
            z[b] = 0.0
        else:
            raise ValueError(f"fill must be one of {config.FILLS}")
    return z
