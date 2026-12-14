#!/bin/bash
# GEN-only campaign for MODEL (convnext_nano|mini|small) on one dataset: per cell, the poisoned expert (seed = rng seed) is trained inside the GEN job.
# 7 factors x 5 rng seeds, no clean expert, no train-user jobs. Usage: DATASET=cifar|svhn sweep_paper_convnext_gen.sh [DRY_RUN=1]
set -uo pipefail
cd /shared/data1/Projects/DLWP/j1067582/martin/JOLT
dry=${1:-1}; DS=${DATASET:?DATASET=cifar|svhn}; MODEL=${MODEL:?MODEL=convnext_nano|convnext_mini|convnext_small}
read -ra FACTORS <<< "${FACTORS:-1 1.25 1.5 2 3 4 6}"
read -ra RNGS <<< "${RNGS:-949338247 949338248 949338249 949338250 949338251}"
d() { awk -v x="$1" -v f="$2" 'BEGIN{printf "%.6g", x / f}'; }
san() { echo "$1" | tr '.' 'p'; }
n=0
for ri in "${!RNGS[@]}"; do
  for f in "${FACTORS[@]}"; do
    tag="hybrid_brk_f$(san "$f")_r${ri}_cnxt${MODEL#convnext_}_${DS}_newexp2"
    if (( n % 2 == 0 )); then parts="rtx6k cypress_dgx"; else parts="cypress_dgx rtx6k"; fi
    n=$((n + 1))
    [ -d ../experiments/federated_experiments/threat_model_direct_trigger_joint_$tag ] && continue
    echo "=== $tag (factor $f, rng ${RNGS[$ri]}, partitions: $parts)"
    env SLURM_ACCOUNT=power SLURM_PARTITIONS="$parts" DRY_RUN=$dry VARIANT_TAG=$tag CHECKPOINT_TAG="" EXPERT_IN_GEN=1 \
      MODEL_FLAG=$MODEL DATASET=$DS GEN_ONLY=1 RNG_SEED=${RNGS[$ri]} SKIP_CENTRALIZED=0 BUDGETS="0" EXPERT_EPOCHS=20 EXPERT_MILESTONES="7 15" \
      TRIGGER_TYPE=hybrid LAMBDA_BD=1.0 LAMBDA_JOINT=1.0 LAMBDA_LPIPS=3 \
      WARP_K=16 PHOTO_LOCAL_GRID=8 CHROMA_GRID=8 TONE_KNOTS=16 \
      EPSILON=$(d 0.0627 $f) WARP_S=$(d 2.0 $f) AFFINE_BUDGET=$(d 0.02 $f) \
      PHOTO_CONTRAST=$(d 0.1 $f) PHOTO_BRIGHTNESS=$(d 0.03 $f) \
      PHOTO_LOCAL_CONTRAST=$(d 0.1 $f) PHOTO_LOCAL_BRIGHTNESS=$(d 0.03 $f) \
      COLOR_MIX=$(d 0.025 $f) KERNEL_BUDGET=$(d 0.15 $f) CHROMA_BUDGET=$(d 0.5 $f) \
      TONE_BUDGET=$(d 0.04 $f) VIGNETTE_BUDGET=$(d 0.08 $f) \
      ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh 2>&1 | grep -E "PHASE|ABORT|FATAL|rror|DONE"
  done
done
