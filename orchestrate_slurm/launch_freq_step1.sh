#!/bin/bash
# Step 1 (invisible trigger): frequency-domain Cb/Cr DCT trigger, eps 4/255, LPIPS 10, expr7 otherwise.
# Usage: [FREQ_BUDGET=.. FREQ_LO=.. FREQ_HI=.. TAG=..] launch_freq.sh <nowarp|warp> [DRY_RUN]
set -euo pipefail
cd /shared/data1/Projects/DLWP/j1067582/martin/JOLT
mode=$1; dry=${2:-1}
export SLURM_ACCOUNT=power SLURM_PARTITIONS="cypress_dgx rtx6k" DRY_RUN=$dry
export CHECKPOINT_TAG=hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_newexpert2 RNG_SEED=949338247
export SKIP_CENTRALIZED=1 BUDGETS="0 150 500 2000 5000" EXPERT_EPOCHS=20 EXPERT_MILESTONES="7 15"
export TRIGGER_TYPE=hybrid WARP_K=8 LAMBDA_BD=1.0 LAMBDA_JOINT=1.0 LAMBDA_LPIPS=10
export EPSILON=0.0157   # 4/255 (was 16/255)
export PHOTO_CONTRAST=0.1 PHOTO_BRIGHTNESS=0.03 PHOTO_LOCAL_CONTRAST=0.1 PHOTO_LOCAL_BRIGHTNESS=0.03
export COLOR_MIX=0.025 KERNEL_BUDGET=0.15 CHROMA_BUDGET=0.5 TONE_BUDGET=0.04 VIGNETTE_BUDGET=0.08
export FREQ_BUDGET=${FREQ_BUDGET:-0.0314} FREQ_LO=${FREQ_LO:-8} FREQ_HI=${FREQ_HI:-62}   # default 8/255 per Cb/Cr DCT coefficient, u+v in [8, 62]
if [ "$mode" = nowarp ]; then
    export WARP_S=0 AFFINE_BUDGET=0
else
    export WARP_S=2.0 AFFINE_BUDGET=0.02
fi
export VARIANT_TAG=${TAG:-hybrid_freq8_eps4_${mode}_lpips10_newexp2}
log=logs_slurm/freq_${mode}_$(date +%Y%m%d_%H%M%S).log
./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh 2>&1 | tee "$log"
