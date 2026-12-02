from pathlib import Path

RAW = Path("/mnt/data/raw")
PROCESSED = Path("/mnt/data/processed")

RELEASES = [f"R{n}" for n in range(1, 12)]
TASK = "contrastChangeDetection"
RUNS = (1, 2, 3)

RT_MIN, RT_MAX = 0.2, 6.0   # seconds; response-time trim bounds
MIN_RUNS = 2

HELD_OUT = "R5"
N_FOLDS = 5
SEED = 0