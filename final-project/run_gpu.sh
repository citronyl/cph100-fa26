#!/usr/bin/env bash
# GPU queue (architecture screen, then full runs of promoted cells). Run in its own tmux from final-project/ with the venv active:
#   bash run_gpu.sh 2>&1 | tee /mnt/data/results/overnight_gpu.log
# Resumable: finished screen cells are skipped when the script is rerun. A failed piece never stops the others.
set -u
export OMP_NUM_THREADS=2      # 5 for the CPU tmux + 2 here = 7 of the 8 threads; the full runs also fit a boosting control
R=/mnt/data/results
mkdir -p "$R"

step() {   # step NAME "command"
  local name="$1" full="$2"
  echo "[$(date +%H:%M)] start  $name"
  if eval "$full" > "$R/log_$name.txt" 2>&1; then echo "[$(date +%H:%M)] OK     $name"
  else echo "[$(date +%H:%M)] FAILED $name (see log_$name.txt)"; fi
}

step zoo_probe   "python main.py zoo --probe"
step zoo_smoke   "python main.py zoo --screen --smoke --epochs 1 --archs base ShallowFBCSPNet"
step zoo_screen  "python main.py zoo --screen --epochs 12"
step zoo_report  "python main.py zoo --report"
step zoo_promote "python main.py zoo --promote"
if [ -s "$R/zoo_promote.txt" ]; then
  while read -r arch label window; do
    step "full_${arch}_${label}_${window}" "python main.py zoo --full $arch $label $window --epochs 12"
    step "eval_${arch}_${label}_${window}" "python main.py evaluate zoo_${arch}_${label}_${window} --keep pre eeg --drop-fold 0 --vs ctl_g"
  done < "$R/zoo_promote.txt"
else
  echo "no architecture beat the base network by the margin; no full runs"
fi
echo "[$(date +%H:%M)] gpu queue done"
