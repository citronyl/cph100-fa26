from pathlib import Path

# folders on the VM
RAW = Path("/mnt/data/raw")
PROCESSED = Path("/mnt/data/processed")
RESULTS = Path("/mnt/data/results")
CHECKPOINTS = Path("/mnt/data/checkpoints")

# data
RELEASES = [f"R{n}" for n in range(1, 12)]
TASK = "contrastChangeDetection"
RUNS = (1, 2, 3)
RT_MIN, RT_MAX = 0.2, 6.0   # seconds; response-time trim bounds
MIN_RUNS = 2                # cohort: children with at least this many runs with trials

# splits
HELD_OUT = "R5"             # release kept as the test set
N_FOLDS = 5                 # CV folds over the other releases
SEED = 0

# windows (seconds from the target onset; the challenge's two published windows)
WINDOWS = {"pre": (-2.0, 0.0), "challenge": (0.5, 2.5)}
EXTRA_WINDOWS = {"last1": (-1.0, 0.0)}     # the last second before the target (CNN only; trials are the press-free 'pre' set)
# sliding windows across the pre period (models.py --slide): fixed in advance, same press-free trials as 'pre'
SLIDE_S, SLIDE_STEP = 0.5, 0.25
SLIDE = [(-2.0 + i * SLIDE_STEP, -2.0 + i * SLIDE_STEP + SLIDE_S) for i in range(int(round((2.0 - SLIDE_S) / SLIDE_STEP)) + 1)]
TARGET_S, FEEDBACK_S = 2.4, 0.4   # the contrast change lasts 2.4 s; the feedback face the next 0.4 s

# EEG segments (windows.py)
SFREQ, N_CH = 100, 129                      # sampling rate (Hz) and channels, from the header check
SEG_S = (-2.0, 2.5)                         # segment around the target (s): covers both windows
N_SAMPLES = int(round((SEG_S[1] - SEG_S[0]) * SFREQ))   # 450
CLIP_UV = 65000                             # stored as float16 in uV; values beyond this are clipped
NORMS = ("train", "run")                    # normalizations every EEG model is run under and compared
FILLS = ("mean", "zero")                    # how a bad channel is replaced after normalizing

# EEG quality (windows.py). Run level: a channel is bad in a run if it is flat (zero robust scale), or its
# robust scale exceeds BAD_RATIO times the run's median channel, or (if BAD_BIG is set) more than BAD_BIG of
# its samples exceed BIG_UV. Trial level: a channel whose peak-to-peak in a trial exceeds P2P_MAX is masked in
# that trial. Masked channels are filled at model time; a trial with fewer than MIN_GOOD unmasked channels is
# discarded. With 128 channels per run, a threshold that flags even 1% of channels flags most runs, so the
# values below are provisional and were set from the threshold table, not tuned.
BAD_RATIO = 20.0     # channel robust scale over this multiple of the run's median channel (99th percentile of the ratio is 5.8)
BAD_BIG = None       # run-level share of samples above BIG_UV (None: off; bursts are masked per trial instead)
BIG_UV = 1000
MAX_BAD = None       # discard a run with more than this many bad channels (None: never)
P2P_MAX = 5000       # mask a channel in a trial if its peak-to-peak (uV) exceeds this
MIN_GOOD = 64        # discard a trial with fewer unmasked channels than this

# CNN hyperparameters. CNN_TUNE changes one setting at a time from CNN_HP (main.py cnn --tune, last-second window,
# trained on folds 1 to 4 and scored on fold 0). A setting replaces the base only if it beats it by TUNE_MARGIN
# in within-child skill, so noise is not picked.
CNN_HP = dict(lr=2e-3, drop=0.4, wd=1e-2, kernel=25)
CNN_TUNE = [("base", {}), ("lr 1e-3", dict(lr=1e-3)), ("lr 4e-3", dict(lr=4e-3)),
            ("dropout 0.2", dict(drop=0.2)), ("dropout 0.6", dict(drop=0.6)),
            ("weight decay 0.1", dict(wd=0.1)), ("kernel 12", dict(kernel=12)), ("kernel 50", dict(kernel=50))]
TUNE_MARGIN = 0.005

# Extra experiments (main.py extra / zoo)
CLUSTER_MIN = 2          # a no-response streak of this many in a row is a cluster
CONTEXT_K = (3, 7)       # add the mean pre-window band power of the k most recent earlier press-free trials
ZOO = [                  # architectures to screen, beyond the 'base' EEGNet-style network already in models.py
    "ShallowFBCSPNet",
    "EEGNeX",
    "EEGConformer",
    "EEGInceptionERP",
    "ATCNet",
    "Deep4Net",
]
ZOO_LR = {"base": 2e-3, "EEGConformer": 1e-3, "ATCNet": 1e-3, "default": 1e-3}
