# Can EEG decode moment-to-moment attention in children?
CPH 100 final project, UC Berkeley, Fall 2026. Assignment requirements: [ASSIGNMENT.md](ASSIGNMENT.md).
## Question
Can EEG decode a child's trial-by-trial response time in the contrast change detection task, or does it only identify which child is being recorded?
## Data
Healthy Brain Network EEG (HBN-EEG), releases 1 to 11, 100 Hz version from the EEG 2025 Challenge. Contrast change detection task only, about 69 GB. Not stored in this repo.
## Environment
Run on a Google Cloud VM:
- g2-standard-8 (8 vCPU, 32 GB RAM), 1x NVIDIA L4, driver 580
- Image `common-cu129-ubuntu-2404-nvidia-580`
- Python 3.12, PyTorch 2.9.1+cu129
- 300 GB data disk mounted at `/mnt/data`
## Setup
```bash
python3 -m venv ~/envs/cph100
source ~/envs/cph100/bin/activate
pip install -r requirements.txt
python check_installation.py
```
All versions, including PyTorch, are pinned in `requirements.txt`.
## Getting the data
```bash
bash scripts/sync_contrast.sh
```
Raw data goes in `/mnt/data/raw/R{1..11}_L100_bdf`. Processed windows, checkpoints and results go in `/mnt/data/processed`, `/mnt/data/checkpoints` and `/mnt/data/results`.
## Layout
(fill in as the code appears)
## Results
(fill in)
