#!/bin/bash
# Break-point sweep: the best trigger (expr7hr_lpips3) with EVERY budget divided by F (grids/knots unchanged), GEN redone
# for each rng seed (same poisoned expert newexpert2/seed0), federated multikrum 3vs7 users at 0/150/500/2000/5000 flips.
# Usage: sweep_break.sh [DRY_RUN=1]   env: FACTORS="1 1.5 2 3 4"  RNGS="949338247 949338248 949338249"  SKIP="tag ..."
set -uo pipefail
cd /shared/data1/Projects/DLWP/j1067582/martin/JOLT
dry=${1:-1}
read -ra FACTORS <<< "${FACTORS:-1 1.5 2 3 4}"
read -ra RNGS <<< "${RNGS:-949338247 949338248 949338249}"
SKIP=" ${SKIP:-} "
d() { awk -v x="$1" -v f="$2" 'BEGIN{printf "%.6g", x / f}'; }
san() { echo "$1" | tr '.' 'p'; }
n=0
for ri in "${!RNGS[@]}"; do
  for f in "${FACTORS[@]}"; do
    tag="hybrid_brk_f$(san "$f")_r${ri}_newexp2"
    if [[ "$SKIP" == *" $tag "* ]]; then echo "[SKIP] $tag"; continue; fi
    # first 4 GENs on rtx6k, then alternate cypress_dgx / rtx6k (each invocation puts its GEN on the first partition)
    if [[ -n "${PARTS:-}" ]]; then parts="$PARTS"; elif (( n < 4 )) || (( n % 2 == 1 )); then parts="rtx6k cypress_dgx"; else parts="cypress_dgx rtx6k"; fi
    n=$((n + 1))
    echo "=== $tag (factor $f, rng ${RNGS[$ri]}, partitions: $parts)"
    env SLURM_ACCOUNT=power SLURM_PARTITIONS="$parts" DRY_RUN=$dry VARIANT_TAG=$tag \
      CHECKPOINT_TAG=hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_newexpert2 RNG_SEED=${RNGS[$ri]} \
      SKIP_CENTRALIZED=${SKIP_CENTRALIZED:-1} BUDGETS="0 150 500 2000 5000" EXPERT_EPOCHS=20 EXPERT_MILESTONES="7 15" \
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
