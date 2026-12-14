#!/bin/bash
# GEN-only campaign for resnet32 / SVHN: 1 poisoned expert (cell f1 r0 trains it), then 7 factors x 5 rng seeds GENs.
# Train-user jobs are NOT submitted (GEN_ONLY=1). Usage: sweep_paper_svhn_gen.sh [DRY_RUN=1]
set -uo pipefail
cd /shared/data1/Projects/DLWP/j1067582/martin/JOLT
dry=${1:-1}
read -ra FACTORS <<< "${FACTORS:-1 1.25 1.5 2 3 4 6}"
read -ra RNGS <<< "${RNGS:-949338247 949338248 949338249 949338250 949338251}"
EXP_TAG=hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_newexpert2_svhn   # expert checkpoint = out/checkpoints/r32p_1xs_$EXP_TAG/seed0
d() { awk -v x="$1" -v f="$2" 'BEGIN{printf "%.6g", x / f}'; }
san() { echo "$1" | tr '.' 'p'; }
n=0; expert_dep=""
for ri in "${!RNGS[@]}"; do
  for f in "${FACTORS[@]}"; do
    first=0; [[ "$f" == "1" && "$ri" == "0" ]] && first=1
    if (( first )); then tag="$EXP_TAG"; ck=""; else tag="hybrid_brk_f$(san "$f")_r${ri}_svhn_newexp2"; ck="$EXP_TAG"; fi
    if (( n % 2 == 0 )); then parts="rtx6k cypress_dgx"; else parts="cypress_dgx rtx6k"; fi
    n=$((n + 1))
    echo "=== $tag (factor $f, rng ${RNGS[$ri]}, partitions: $parts, expert_dep=${expert_dep:-none})"
    out=$(env SLURM_ACCOUNT=power SLURM_PARTITIONS="$parts" DRY_RUN=$dry VARIANT_TAG=$tag CHECKPOINT_TAG=$ck EXTRA_GEN_DEP="$expert_dep" \
      MODEL_FLAG=r32p DATASET=svhn GEN_ONLY=1 RNG_SEED=${RNGS[$ri]} SKIP_CENTRALIZED=0 BUDGETS="0" EXPERT_EPOCHS=20 EXPERT_MILESTONES="7 15" \
      TRIGGER_TYPE=hybrid LAMBDA_BD=1.0 LAMBDA_JOINT=1.0 LAMBDA_LPIPS=3 \
      WARP_K=16 PHOTO_LOCAL_GRID=8 CHROMA_GRID=8 TONE_KNOTS=16 \
      EPSILON=$(d 0.0627 $f) WARP_S=$(d 2.0 $f) AFFINE_BUDGET=$(d 0.02 $f) \
      PHOTO_CONTRAST=$(d 0.1 $f) PHOTO_BRIGHTNESS=$(d 0.03 $f) \
      PHOTO_LOCAL_CONTRAST=$(d 0.1 $f) PHOTO_LOCAL_BRIGHTNESS=$(d 0.03 $f) \
      COLOR_MIX=$(d 0.025 $f) KERNEL_BUDGET=$(d 0.15 $f) CHROMA_BUDGET=$(d 0.5 $f) \
      TONE_BUDGET=$(d 0.04 $f) VIGNETTE_BUDGET=$(d 0.08 $f) \
      ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh 2>&1 | grep -v "Config written\|line 406\|^  ")
    echo "$out" | grep -E "PHASE|ABORT|FATAL|rror|DONE|missing" 
    if (( first )) && [[ "$dry" != "1" ]]; then
      b=$(echo "$out" | sed -n 's/.*EXPERT submitted -> barrier \([0-9]*\).*/\1/p')
      [[ -z "$b" ]] && { echo "[ABORT] no expert barrier id"; exit 1; }
      expert_dep="afterok:$b"
    fi
  done
done
