#!/bin/bash
set -uo pipefail
J=/shared/data1/Projects/DLWP/j1067582/martin/JOLT
cd $J
unset PYTHONPATH PYTHONHOME || true
export PATH="$J/envs/flip_x86_64/bin:$PATH"
IFS='|' read -r idx rel dep < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $J/tu_mini_cifar/tasks.txt)
BUD="0 10 50 100 150 300 1000 2000 5000"
echo "[tu] $SLURM_JOB_ID $(hostname) $(uname -m) tache=$SLURM_ARRAY_TASK_ID $dep $rel $(date +%H:%M:%S)"
fails=0
ok=1; for b in $BUD; do [ -f experiments/$rel/select_flips/${b}_idx_flipped.npy ] || ok=0; done
if [ $ok = 0 ]; then python -u run_experiment.py $rel/select_flips || { echo "[tu] ECHEC select_flips"; exit 1; }; fi
for b in $BUD; do
  if [ -f experiments/$rel/train_user_$b/logs/federated_train_user_metrics.json ]; then echo "[tu] budget $b deja fait"; continue; fi
  s=$(date +%s)
  python -u run_experiment.py $rel/train_user_$b && echo "[tu] budget $b OK en $(( $(date +%s)-s )) s" || { echo "[tu] budget $b ECHEC"; fails=$((fails+1)); }
done
echo "[tu] fin echecs=$fails $(date +%H:%M:%S)"
exit $fails
