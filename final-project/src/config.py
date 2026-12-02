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
