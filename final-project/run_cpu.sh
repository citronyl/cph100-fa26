#!/usr/bin/env bash
# CPU queue (ridge, boosting, run- and child-level tests). Run in its own tmux from final-project/ with the venv active:
#   bash run_cpu.sh 2>&1 | tee /mnt/data/results/overnight_cpu.log
# Each piece is smoke-tested on a few children first; a failed smoke test skips that piece. A failed piece never stops the others.
set -u
export OMP_NUM_THREADS=5
R=/mnt/data/results
mkdir -p "$R"

step() {   # step NAME "smoke command (may be empty)" "full command"
  local name="$1" smoke="$2" full="$3"
  echo "[$(date +%H:%M)] start  $name"
  if [ -n "$smoke" ] && ! eval "$smoke" > "$R/log_smoke_$name.txt" 2>&1; then
    echo "[$(date +%H:%M)] FAILED $name (smoke test; see log_smoke_$name.txt)"; return
  fi
  if eval "$full" > "$R/log_$name.txt" 2>&1; then echo "[$(date +%H:%M)] OK     $name"
  else echo "[$(date +%H:%M)] FAILED $name (see log_$name.txt)"; fi
}

step child_clusters ""                                          "python main.py extra --child-clusters"
step runlevel       "python main.py extra --runlevel --smoke"   "python main.py extra --runlevel"
step label_cluster  "python main.py extra --label cluster --smoke" "python main.py extra --label cluster"
step label_onset    "python main.py extra --label onset --smoke"   "python main.py extra --label onset"
step context        "python main.py extra --context --smoke"       "python main.py extra --context"
step eval_cluster   "" "python main.py evaluate lab_cluster --keep pre eeg --vs cluster_ghist_pre"
step eval_onset     "" "python main.py evaluate lab_onset --keep pre eeg --vs onset_ghist_pre"
step eval_context   "" "python main.py evaluate context --keep pre eeg --vs hist_g"
echo "[$(date +%H:%M)] cpu queue done"
