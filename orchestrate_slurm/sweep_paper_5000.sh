#!/bin/bash
# Paper campaign: break-point sweep extended to 7 factors x 5 rng seeds x 8 flip budgets, centralized + multikrum 3vs7.
# Cells whose trigger already exists (old break-point sweep) are reused with SKIP_GEN=1 and only the missing budgets.
# Usage: sweep_paper_slurm.sh [DRY_RUN=1]
set -uo pipefail
cd /shared/data1/Projects/DLWP/j1067582/martin/JOLT
dry=${1:-1}
read -ra FACTORS <<< "${FACTORS:-1 1.25 1.5 2 3 4 6}"
read -ra RNGS <<< "${RNGS:-949338247 949338248 949338249 949338250 949338251}"
ALL_BUDGETS="5000"
NEW_BUDGETS="5000"
d() { awk -v x="$1" -v f="$2" 'BEGIN{printf "%.6g", x / f}'; }
san() { echo "$1" | tr '.' 'p'; }
for ri in "${!RNGS[@]}"; do
  for f in "${FACTORS[@]}"; do
    if [[ "$f" == "1" && "$ri" == "0" ]]; then tag="hybrid_expr7hr_lpips3_newexp2"; else tag="hybrid_brk_f$(san "$f")_r${ri}_newexp2"; fi
    trig="experiments/federated_experiments/threat_model_direct_trigger_joint_${tag}/r32p/cifar/1vs0/mean/seed0/gen_labels_trigger_joint/trigger/opt_trig_direct_joint_stripe_r32p_cifar_1vs0.pt"
    m="experiments/federated_experiments/threat_model_direct_trigger_joint_${tag}/r32p/cifar/1vs0/mean/seed0/multikrum_3vs7/train_user_5000/logs/federated_train_user_metrics.json"
    if [[ -f "$m" ]]; then echo "[SKIP] $tag already has 5000"; continue; fi
    if [[ -f "$trig" ]]; then sg=1; b="$NEW_BUDGETS"; else sg=0; b="$ALL_BUDGETS"; fi
    echo "=== $tag (factor $f, rng ${RNGS[$ri]}, SKIP_GEN=$sg, budgets: $b)"
    env SLURM_ACCOUNT=power SLURM_PARTITIONS="rtx6k" DRY_RUN=$dry VARIANT_TAG=$tag SKIP_GEN=$sg \
      CHECKPOINT_TAG=hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_newexpert2 RNG_SEED=${RNGS[$ri]} \
      SKIP_CENTRALIZED=0 BUDGETS="$b" EXPERT_EPOCHS=20 EXPERT_MILESTONES="7 15" \
      TRIGGER_TYPE=hybrid LAMBDA_BD=1.0 LAMBDA_JOINT=1.0 LAMBDA_LPIPS=3 \
      WARP_K=16 PHOTO_LOCAL_GRID=8 CHROMA_GRID=8 TONE_KNOTS=16 \
      EPSILON=$(d 0.0627 $f) WARP_S=$(d 2.0 $f) AFFINE_BUDGET=$(d 0.02 $f) \
      PHOTO_CONTRAST=$(d 0.1 $f) PHOTO_BRIGHTNESS=$(d 0.03 $f) \
      PHOTO_LOCAL_CONTRAST=$(d 0.1 $f) PHOTO_LOCAL_BRIGHTNESS=$(d 0.03 $f) \
      COLOR_MIX=$(d 0.025 $f) KERNEL_BUDGET=$(d 0.15 $f) CHROMA_BUDGET=$(d 0.5 $f) \
      TONE_BUDGET=$(d 0.04 $f) VIGNETTE_BUDGET=$(d 0.08 $f) \
      ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh 2>&1 | grep -v "Config written\|line 406\|^  "
  done
done
