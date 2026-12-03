# Can EEG predict a child's trial-to-trial reaction time beyond their own typical speed?

CPH 100 / Data C146 final project, UC Berkeley, Fall 2026. Solo project. Assignment requirements: [ASSIGNMENT.md](ASSIGNMENT.md). The written report is submitted separately and is not stored in this repo.

## Question

Does EEG recorded in the 2 s before a target in the contrast change detection task predict a child's trial-to-trial reaction time (RT) beyond that child's own typical speed? Every model is scored on its *within-child skill*: how much trial-level error it removes beyond a prediction that is constant for each child. Reaction time is a behavioral proxy. The project does not measure attention and uses no diagnoses.

## Data

Healthy Brain Network EEG (HBN-EEG), releases 1 to 11, 100 Hz version from the EEG 2025 Challenge. Contrast change detection task only, about 69 GB. Not stored in this repo. Only the open files are used: age, sex, release, task events and, in one exploratory test, the parent-reported CBCL attention factor.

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
bash file_sync.sh
```

This syncs the contrast change detection files, `participants.*`, `dataset_description.json`, `README` and `code/*` of releases 1 to 11 from `s3://nmdatasets/NeurIPS25/` into `/mnt/data/raw/R{1..11}_L100_bdf`. Derived data goes in `/mnt/data/processed`, predictions and scores in `/mnt/data/results`, and model checkpoints in `/mnt/data/checkpoints`.

## Layout

```
final-project/
  main.py                 entry point, one subcommand per step
  src/
    config.py             paths, thresholds, windows, hyperparameters
    data_utils.py         participants, events, trial table, child-level folds
    baselines.py          global mean, age+sex, +release, behavior history, trait ceiling
    windows.py            press-free flags, header checks, segment cutting, bad-channel masking, normalization
    models.py             band-power ridge, gradient boosting, sliding windows, miss label, side decoding, CNN
    extra.py              streak labels, context windows, run-level and child-level tests
    zoo.py                architecture screen (braindecode networks)
    shift.py              age-shift test
    evaluate.py           between/within scoring with bootstrap intervals over children
  exploration.ipynb       population and data-quality audit (does not import the pipeline)
  run_cpu.sh, run_gpu.sh  overnight queues
  file_sync.sh            data download
  check_installation.py   import check
  requirements.txt        pinned versions
```

## Running the pipeline

Run from `final-project/` with the venv active. Each step reads the files the earlier ones wrote. Every model writes `preds_<name>.csv` to `/mnt/data/results`, and `evaluate` scores any of them the same way. Add `--help` to a subcommand for its options.

1. **Trial table and splits**
   - `python main.py trials` writes `trials.csv` and `run_summary.csv`.
   - `python main.py splits` writes `splits.csv`: release 5 is the test set, the other children get 5 child-disjoint folds.
2. **Baselines**
   - `python main.py baselines` writes `preds_baselines.csv`.
   - `python main.py evaluate` scores it.
3. **Windows and EEG segments**
   - `python main.py windows` writes `window_flags.csv`, the press-free rule for the pre-target window.
   - `python main.py windows --check` reads one `.bdf` header per cohort run.
   - `python main.py windows --cut` writes one -2.0 to +2.5 s segment per cohort trial (`segments.f16` and its index and run statistics).
   - `python main.py windows --channels` writes `eeg_flags.csv` and reports the bad-channel rule.
4. **EEG models**
   - `python main.py models` fits the band-power ridge (EEG only and history+EEG, pre and challenge windows).
   - `python main.py models --hist-control` adds the history-only ridge control.
   - `--gbm`, `--slide`, `--slide-gbm` and `--miss` run boosting, sliding-window ridge, sliding-window boosting and the miss label.
   - `--side` runs the side-decoding leakage check.
   - `python main.py cnn --tune --epochs 12` tunes the CNN on fold 0. `python main.py cnn --tuned` fits it with the settings in `cnn_tuned.json`.
5. **Scoring**
   - Score on the trials every model can be scored on with `--keep pre eeg`, and name the matched control with `--vs`. For example, `python main.py evaluate ridge --keep pre eeg --vs hist_pre` and `python main.py evaluate gbm --keep pre eeg --vs gbm_hist_pre`.
   - Several prediction files can be combined (`evaluate ridge gbm cnnt_s0 ...`).
   - `--drop-fold 0` leaves out the fold used to tune the CNN.
   - `--by age_band|sex|rel|age_group` scores subgroups.
6. **Exploratory tests**
   - `python main.py extra --label cluster` and `--label onset` fit streak labels, `--context` adds EEG from earlier trials, `--runlevel-qc` runs the run-level test with recording quality controlled, and `--child-clusters` runs the child-level behavior test.
   - `python main.py extra --shift` runs the age-shift test.
   - `python main.py zoo --probe | --screen | --report | --promote | --full ARCH LABEL WINDOW` runs the architecture screen.
   - Add `--smoke` to `extra` and `zoo --screen` for a few-children test.
7. **Queues**
   - `run_cpu.sh` runs the child-level, run-level, label and context tests, then scores them.
   - `run_gpu.sh` runs the architecture screen, then full runs and scoring of the architectures that beat the base network by the margin in `config.py`.
   - Both smoke-test each piece first and keep going if one fails. Run each in its own tmux.

## Results

Numbers are from the written report. Skill is measured against the training mean, and intervals come from bootstrapping children.

- **Cohort.** 1,688 children and 123,514 trials (104,324 with a valid RT). After the press-free and EEG rules, 95,580 trials are scored. Release 5 (257 children) is held out.
- **Where the variance is.** 19.1% of log RT variance is between children (95% CI 17.3 to 21.0%) and 80.9% is within a child.
- **Behavior baselines.** History from earlier trials in the run explains 11 to 14% of trial-level variance, almost all between children. Its within-child skill is slightly negative (-0.022 ridge, -0.012 boosting, in cross-validation).
- **EEG before the target.** EEG-only models have a small positive total skill (about +0.01) that comes from between children. Their within-child skill is within 0.003 of zero for ridge, boosting and the CNN. Adding EEG to a history model does not meet the decision rule fixed in advance (within-child skill above the matched control in cross-validation, same sign on Release 5).
- **Controls.** Side decoding is at chance in the pre window (AUC 0.505) and above chance in the challenge window (0.671). The CNN passes the RT positive control in the challenge window (fold 0, +0.047). Ridge and boosting do not, so their RT nulls rest on the CNN's.
- **Age shift.** Training on one age group and scoring the other leaves the within-child result unchanged.
- **Exploratory leads, not findings.** A run-level EEG signal for miss rate (the cross-validation interval touches 0) and a small gain for the attention factor on Release 5. Both are treated as hypotheses.
- **Test count.** 168 model specifications were scored, 131 of them using EEG.

## Data use

HBN-EEG is licensed CC-BY-SA 4.0. Diagnoses are not public and are not used.
