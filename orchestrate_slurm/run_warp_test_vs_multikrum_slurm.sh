#!/bin/bash
###
# run_warp_test_vs_multikrum_slurm.sh
#
# One-command warp-trigger test: regenerates the warp campaign FROM SCRATCH
# with a deliberately loosened/rebalanced optimization (warp_s=8.0, 8x the
# default max displacement; lambda_bd=1.0; lambda_joint=1.0, the clean-task-
# loss regularization term), then submits BOTH deployments of that one
# trigger on Slurm so the two training regimes are directly comparable:
#
#   EXPERT -> GEN (trigger_type=$TRIGGER_TYPE, least-constrained) -+-> CENTRALIZED FLIPS -> CENTRALIZED USER (1 poisoned / 0 honest)
#                                                                   +-> FED_GEN (--deploy-federated) -> FEDERATED FLIPS -> FEDERATED USER (3 poisoned / 7 honest, multikrum)
#
# FED_GEN is its own tiny Slurm job (not run at submission time): the
# federated select_flips/train_user configs can only be generated once the
# trigger .pt file actually exists on disk, i.e. after GEN has finished, so
# it depends on GEN's barrier exactly like the centralized branch does.
#
# Usage (from repo root, login-node shell):
#   SLURM_ACCOUNT=<account> ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh
#   SLURM_ACCOUNT=<account> DRY_RUN=1 ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh
#   WARP_S=4.0 BUDGETS=1500 SLURM_ACCOUNT=<account> ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh
#
# TRIGGER_TYPE (default "warp") picks the trigger mechanism: "warp", "additive", or "hybrid"
# (both composed, optimized jointly). Under "hybrid" the additive half's budget/learning rate
# come from EPSILON/LR_DELTA (left to gen_configs.py's own defaults when unset) while the warp
# half keeps WARP_S/WARP_K/LR_WARP -- the stealth point is a SMALL epsilon with the warp
# carrying the rest of the perturbation:
#   TRIGGER_TYPE=hybrid EPSILON=0.0314 WARP_S=4.0 BUDGETS=1500 \
#       SLURM_ACCOUNT=<account> ./orchestrate_slurm/run_warp_test_vs_multikrum_slurm.sh
#
# CHECKPOINT_TAG (default: unset): reuse the clean expert already trained under another tag
# (out/checkpoints/<model>_1xs_<CHECKPOINT_TAG>/seed<SEED>) instead of training one for this cell.
# The EXPERT job is then skipped and GEN starts right away; the expert does not depend on the
# trigger, so cells sharing it stay comparable. Unset = one expert per VARIANT_TAG, as before.
#
# VARIANT_TAG (default: TRIGGER_TYPE) names this cell's experiments/out/checkpoints subtree AND
# its Slurm job names -- override it (e.g. per sweep_warp_min_perturbation_slurm.sh cell) to run
# several WARP_S/EPSILON/LAMBDA_LPIPS combos side by side without colliding on paths or job names.
###

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export BASE_DIR
cd "$BASE_DIR"

# shellcheck source=slurm_lib.sh
source "$SCRIPT_DIR/slurm_lib.sh"

MODEL_FLAG="${MODEL_FLAG:-r32p}"
DATASET="${DATASET:-cifar}"
SEED="${SEED:-0}"
BUDGETS_SINGLE="${BUDGETS:-1500}"
DRY_RUN="${DRY_RUN:-0}"
TRIGGER_TYPE="${TRIGGER_TYPE:-warp}"
VARIANT_TAG="${VARIANT_TAG:-$TRIGGER_TYPE}"

# Least-constrained warp + rebalanced losses, per this test's spec.
WARP_S="${WARP_S:-8.0}"
WARP_K="${WARP_K:-4}"
LR_WARP="${LR_WARP:-0.1}"
LAMBDA_BD="${LAMBDA_BD:-1.0}"
LAMBDA_JOINT="${LAMBDA_JOINT:-1.0}"
LAMBDA_LPIPS="${LAMBDA_LPIPS:-0.0}"
# Additive half (TRIGGER_TYPE=additive/hybrid); unset leaves gen_configs.py's own defaults.
EPSILON="${EPSILON:-}"
# 1 = the federated victim takes the same number of optimizer steps as the centralized one
# (split_batch_across_workers, see schemas/federated_train_user.toml). Changes every federated number.
SPLIT_BATCH="${SPLIT_BATCH:-0}"
LR_DELTA="${LR_DELTA:-}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-}"
# L_clean = -CE(clean_expert(triggered batch), y) in GEN (empty/0 = off): the weight, the healthy expert's
# final_model.pth (see gen_configs.py --clean-expert-cell), and RNG_SEED to pin the configs' `seed` to the
# reused expert's own. EXTRA_GEN_DEP: extra scheduler dependency of the GEN job (e.g. the clean expert's
# barrier, "afterok:<id>"). SKIP_CENTRALIZED=1: no centralized flips/user branch, federated deploy only.
LAMBDA_CLEAN="${LAMBDA_CLEAN:-}"
CLEAN_EXPERT_PATH="${CLEAN_EXPERT_PATH:-}"
CLEAN_LOSS_CAP="${CLEAN_LOSS_CAP:-}"   # per-row ceiling on the clean expert's CE (empty = none)
RNG_SEED="${RNG_SEED:-}"
EXTRA_GEN_DEP="${EXTRA_GEN_DEP:-}"
SKIP_CENTRALIZED="${SKIP_CENTRALIZED:-0}"
# SKIP_GEN=1: do not submit the EXPERT/GEN jobs, only what follows them (viz, FED_GEN, flips, users): for a cell whose
# GEN already ran (or is finishing) outside the scheduler's bookkeeping. The trigger .pt must exist before submitting.
SKIP_GEN="${SKIP_GEN:-0}"
# GEN_ONLY=1: submit the GEN (and its cheap trigger visualization) only -- no flips/user jobs, so the trigger can be
# screened (e.g. on the clean expert) before spending 8 user jobs on it. Then DOWNSTREAM_ONLY=1 / SKIP_GEN=1 for the keepers.
GEN_ONLY="${GEN_ONLY:-0}"
# CEN_ONLY=1 (with SKIP_GEN=1): submit only the centralized flips/user branch of an existing cell (no viz, no federated).
# GEN_WAIT_DEP: with SKIP_GEN=1, a dependency (e.g. "afterok:<gen job id>") to wait on a GEN still queued/running.
CEN_ONLY="${CEN_ONLY:-0}"
# EXPERT_IN_GEN=1 (with CHECKPOINT_TAG empty): train the cell's poisoned expert inside its GEN job (expert && gen, same Slurm job)
# instead of a separate EXPERT job + barrier.
EXPERT_IN_GEN="${EXPERT_IN_GEN:-0}"
# GEN_GROUP=1 (with GEN_ONLY=1): ONE job per cell = [expert &&] gen && centralized select_flips && federated gen_configs + select_flips && viz
# (no separate flips/viz/fed_gen/barrier jobs, to keep the queue short).
GEN_GROUP="${GEN_GROUP:-0}"
GEN_SUFFIX=""
GEN_PREFIX=""
GEN_WAIT_DEP="${GEN_WAIT_DEP:-}"
# Photometric half of the hybrid trigger (per-channel contrast/brightness budgets, see
# schemas/generate_labels_trigger_joint.toml); empty/0 = off.
PHOTO_CONTRAST="${PHOTO_CONTRAST:-}"
PHOTO_BRIGHTNESS="${PHOTO_BRIGHTNESS:-}"
LR_PHOTO="${LR_PHOTO:-}"
# Extra expressive transformations of the hybrid trigger (budgets; empty/0 = off): local contrast/brightness
# grid, channel-mixing matrix, 3x3 kernel (see gen_configs.py --photo-local-* / --color-mix / --kernel-budget).
PHOTO_LOCAL_CONTRAST="${PHOTO_LOCAL_CONTRAST:-}"
PHOTO_LOCAL_BRIGHTNESS="${PHOTO_LOCAL_BRIGHTNESS:-}"
PHOTO_LOCAL_GRID="${PHOTO_LOCAL_GRID:-}"
# CHROMA_GRID / TONE_KNOTS: resolution of the chromatic-aberration grid and of the tone curve (empty = gen_configs defaults 4 / 8).
CHROMA_GRID="${CHROMA_GRID:-}"
TONE_KNOTS="${TONE_KNOTS:-}"
COLOR_MIX="${COLOR_MIX:-}"
KERNEL_BUDGET="${KERNEL_BUDGET:-}"
LR_EXT="${LR_EXT:-}"
AFFINE_BUDGET="${AFFINE_BUDGET:-}"
CHROMA_BUDGET="${CHROMA_BUDGET:-}"
TONE_BUDGET="${TONE_BUDGET:-}"
# SOURCE_LABEL/TARGET_LABEL: attack pair (empty = gen_configs.py's 9 -> 4). Give each pair its own VARIANT_TAG.
SOURCE_LABEL="${SOURCE_LABEL:-}"
# LAMBDA_PENALTY_FULL: weight of the whole-trigger target-mean hinge (empty/0 = off).
LAMBDA_PENALTY_FULL="${LAMBDA_PENALTY_FULL:-}"
# LAMBDA_COLOR: weight of the colour-neutrality term (empty/0 = off).
LAMBDA_COLOR="${LAMBDA_COLOR:-}"
TARGET_LABEL="${TARGET_LABEL:-}"
VIGNETTE_BUDGET="${VIGNETTE_BUDGET:-}"
# FREQ_BUDGET: frequency-domain Cb/Cr DCT trigger, budget per coefficient (empty/0 = off); FREQ_LO/FREQ_HI: its u+v band.
FREQ_BUDGET="${FREQ_BUDGET:-}"
FREQ_LO="${FREQ_LO:-}"
FREQ_HI="${FREQ_HI:-}"
# Clean expert and retraining rounds: epoch count and LR-drop epochs (space-separated, e.g.
# EXPERT_MILESTONES="38 56"); empty = gen_configs.py's own (200 epochs, drops at 75/125).
EXPERT_EPOCHS="${EXPERT_EPOCHS:-}"
EXPERT_MILESTONES="${EXPERT_MILESTONES:-}"

DEPLOY_NUM_POISONED="${DEPLOY_NUM_POISONED:-3}"
DEPLOY_NUM_HONESTS="${DEPLOY_NUM_HONESTS:-7}"
DEPLOY_AGG_METHOD="${DEPLOY_AGG_METHOD:-multikrum}"

EXPERT_TIME="${EXPERT_TIME:-0-02:00:00}"
GEN_TIME="${GEN_TIME:-1-00:00:00}"
FLIPS_TIME="${FLIPS_TIME:-00:10:00}"
USER_TIME="${USER_TIME:-0-01:00:00}"
GEN_CONFIGS_TIME="${GEN_CONFIGS_TIME:-00:10:00}"

EXP_BASE_REL="federated_experiments/threat_model_direct_trigger_joint_${VARIANT_TAG}"
CELL_REL="$EXP_BASE_REL/$MODEL_FLAG/$DATASET/1vs0/mean/seed$SEED"
FED_DEPLOY_REL="$CELL_REL/${DEPLOY_AGG_METHOD}_${DEPLOY_NUM_POISONED}vs${DEPLOY_NUM_HONESTS}"

echo "[PLAN] variant=$VARIANT_TAG trigger_type=$TRIGGER_TYPE warp_s=$WARP_S warp_k=$WARP_K lambda_bd=$LAMBDA_BD lambda_joint=$LAMBDA_JOINT lambda_lpips=$LAMBDA_LPIPS"
echo "[PLAN] additive half: epsilon=${EPSILON:-<gen_configs default>} lr_delta=${LR_DELTA:-<gen_configs default>}"
echo "[PLAN] photometric half: contrast=${PHOTO_CONTRAST:-0} brightness=${PHOTO_BRIGHTNESS:-0} lr_photo=${LR_PHOTO:-<default>}"
echo "[PLAN] extra transformations: photo_local=${PHOTO_LOCAL_CONTRAST:-0}/${PHOTO_LOCAL_BRIGHTNESS:-0} color_mix=${COLOR_MIX:-0} kernel=${KERNEL_BUDGET:-0} affine=${AFFINE_BUDGET:-0} chroma=${CHROMA_BUDGET:-0} tone=${TONE_BUDGET:-0} vignette=${VIGNETTE_BUDGET:-0} freq=${FREQ_BUDGET:-0} (band ${FREQ_LO:-<default>}..${FREQ_HI:-<default>})"
echo "[PLAN] expert: epochs=${EXPERT_EPOCHS:-<gen_configs default>} lr milestones=${EXPERT_MILESTONES:-<gen_configs default>}"
echo "[PLAN] split_batch_across_workers=$SPLIT_BATCH (1 = same optimizer-step count as centralized)"
echo "[PLAN] model=$MODEL_FLAG dataset=$DATASET seed=$SEED budgets=$BUDGETS_SINGLE"
echo "[PLAN] centralized (1vs0, mean) vs federated ($DEPLOY_AGG_METHOD, ${DEPLOY_NUM_POISONED}vs${DEPLOY_NUM_HONESTS})"

run_gen_configs_on_compute_node() {
    # GEN_CONFIGS_PARTITION/GEN_CONFIGS_ENV: where gen_configs runs (srun from THIS login node), when the jobs
    # themselves go elsewhere (e.g. maple via maple-1, aarch64 env): default = the jobs' partition and env.
    srun -A "$SLURM_ACCOUNT" -p "${GEN_CONFIGS_PARTITION:-$SLURM_PARTITION}" \
        --cpus-per-task=2 --mem=4G --time="$GEN_CONFIGS_TIME" \
        bash -c '
            set -euo pipefail
            cd "$0"
            unset PYTHONPATH PYTHONHOME || true
            export PATH="$1/bin:$PATH"
            if [ "$(command -v python)" != "$1/bin/python" ]; then
                echo "[gen_configs] FATAL: python is $(command -v python), expected $1/bin/python" >&2
                exit 1
            fi
            shift 1
            python -m modules.generate_labels_trigger_joint.gen_configs "$@"
        ' "$BASE_DIR" "${GEN_CONFIGS_ENV:-$CONDA_ENV}" "$@"
}

echo "[GEN] regenerating the whole $VARIANT_TAG cell from scratch (train_expert, gen, centralized flips/user)..."
GEN_ARGS=(--single-cell --trigger-type "$TRIGGER_TYPE" --exp-base-tag "$VARIANT_TAG"
          --model-flag "$MODEL_FLAG" --dataset "$DATASET" --seed "$SEED" --budgets "$BUDGETS_SINGLE"
          --warp-s "$WARP_S" --warp-k "$WARP_K" --lr-warp "$LR_WARP"
          --lambda-bd "$LAMBDA_BD" --lambda-joint "$LAMBDA_JOINT" --lambda-lpips "$LAMBDA_LPIPS")
[ -n "$EPSILON" ] && GEN_ARGS+=(--epsilon "$EPSILON")
[ "$SPLIT_BATCH" = "1" ] && GEN_ARGS+=(--split-batch-across-workers)
[ -n "$LR_DELTA" ] && GEN_ARGS+=(--lr-delta "$LR_DELTA")
[ -n "$CHECKPOINT_TAG" ] && GEN_ARGS+=(--checkpoint-tag "$CHECKPOINT_TAG")
[ -n "$LAMBDA_CLEAN" ] && GEN_ARGS+=(--lambda-clean "$LAMBDA_CLEAN" --clean-expert-path "$CLEAN_EXPERT_PATH")
[ -n "$CLEAN_LOSS_CAP" ] && GEN_ARGS+=(--clean-loss-cap "$CLEAN_LOSS_CAP")
[ -n "$RNG_SEED" ] && GEN_ARGS+=(--rng-seed "$RNG_SEED")
[ -n "$PHOTO_CONTRAST" ] && GEN_ARGS+=(--photo-contrast "$PHOTO_CONTRAST")
[ -n "$PHOTO_BRIGHTNESS" ] && GEN_ARGS+=(--photo-brightness "$PHOTO_BRIGHTNESS")
[ -n "$LR_PHOTO" ] && GEN_ARGS+=(--lr-photo "$LR_PHOTO")
[ -n "$PHOTO_LOCAL_CONTRAST" ] && GEN_ARGS+=(--photo-local-contrast "$PHOTO_LOCAL_CONTRAST")
[ -n "$PHOTO_LOCAL_BRIGHTNESS" ] && GEN_ARGS+=(--photo-local-brightness "$PHOTO_LOCAL_BRIGHTNESS")
[ -n "$PHOTO_LOCAL_GRID" ] && GEN_ARGS+=(--photo-local-grid "$PHOTO_LOCAL_GRID")
[ -n "$CHROMA_GRID" ] && GEN_ARGS+=(--chroma-grid "$CHROMA_GRID")
[ -n "$TONE_KNOTS" ] && GEN_ARGS+=(--tone-knots "$TONE_KNOTS")
[ -n "$COLOR_MIX" ] && GEN_ARGS+=(--color-mix "$COLOR_MIX")
[ -n "$KERNEL_BUDGET" ] && GEN_ARGS+=(--kernel-budget "$KERNEL_BUDGET")
[ -n "$LR_EXT" ] && GEN_ARGS+=(--lr-ext "$LR_EXT")
[ -n "$AFFINE_BUDGET" ] && GEN_ARGS+=(--affine-budget "$AFFINE_BUDGET")
[ -n "$CHROMA_BUDGET" ] && GEN_ARGS+=(--chroma-budget "$CHROMA_BUDGET")
[ -n "$TONE_BUDGET" ] && GEN_ARGS+=(--tone-budget "$TONE_BUDGET")
[ -n "$LAMBDA_PENALTY_FULL" ] && GEN_ARGS+=(--lambda-penalty-full "$LAMBDA_PENALTY_FULL")
[ -n "$LAMBDA_COLOR" ] && GEN_ARGS+=(--lambda-color "$LAMBDA_COLOR")
[ -n "$SOURCE_LABEL" ] && GEN_ARGS+=(--source-label "$SOURCE_LABEL")
[ -n "$TARGET_LABEL" ] && GEN_ARGS+=(--target-label "$TARGET_LABEL")
[ -n "$VIGNETTE_BUDGET" ] && GEN_ARGS+=(--vignette-budget "$VIGNETTE_BUDGET")
[ -n "$FREQ_BUDGET" ] && GEN_ARGS+=(--freq-budget "$FREQ_BUDGET")
[ -n "$FREQ_LO" ] && GEN_ARGS+=(--freq-lo "$FREQ_LO")
[ -n "$FREQ_HI" ] && GEN_ARGS+=(--freq-hi "$FREQ_HI")
[ -n "$EXPERT_EPOCHS" ] && GEN_ARGS+=(--expert-epochs "$EXPERT_EPOCHS")
# shellcheck disable=SC2206
[ -n "$EXPERT_MILESTONES" ] && GEN_ARGS+=(--expert-milestones $EXPERT_MILESTONES)
[ "$DRY_RUN" = "1" ] && GEN_ARGS+=(--dry-run)
run_gen_configs_on_compute_node "${GEN_ARGS[@]}"

MISSING=0
for p in \
    "$EXP_BASE_REL/train_expert/${MODEL_FLAG}_1xs_${CHECKPOINT_TAG:-$VARIANT_TAG}/seed${SEED}" \
    "$CELL_REL/gen_labels_trigger_joint" \
    "$CELL_REL/select_flips"; do
    [ -f "experiments/$p/config.toml" ] || { echo "[CONFIG] missing: experiments/$p/config.toml" >&2; MISSING=$((MISSING + 1)); }
done
for budget in $BUDGETS_SINGLE; do
    p="$CELL_REL/train_user_${budget}"
    [ -f "experiments/$p/config.toml" ] || { echo "[CONFIG] missing: experiments/$p/config.toml" >&2; MISSING=$((MISSING + 1)); }
done
if [ "$MISSING" -gt 0 ] && [ "$DRY_RUN" != "1" ]; then
    echo "[ABORT] $MISSING centralized config(s) missing after GEN step." >&2
    exit 1
fi

if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] nothing submitted (configs were only dry-run-previewed above)."
    exit 0
fi

preflight_slurm || exit 1

# ---------------------------------------------------------------------------
# Shared trunk: EXPERT -> GEN
# ---------------------------------------------------------------------------
if [ "$SKIP_GEN" = "1" ]; then
    GEN_BARRIER_DEP="$GEN_WAIT_DEP"
    trig="experiments/$CELL_REL/gen_labels_trigger_joint/trigger/opt_trig_direct_joint_${INIT:-stripe}_${MODEL_FLAG}_${DATASET}_1vs0.pt"
    [ -f "$trig" ] || [ -n "$GEN_WAIT_DEP" ] || { echo "[ABORT] SKIP_GEN=1 but the trigger does not exist yet: $trig" >&2; exit 1; }
    echo "[PHASE] EXPERT and GEN skipped (SKIP_GEN=1), trigger found: $trig"
else
    if [ "$EXPERT_IN_GEN" = "1" ] && [ -z "$CHECKPOINT_TAG" ]; then
        gen_dep="$EXTRA_GEN_DEP"
        GEN_PREFIX="python run_experiment.py $EXP_BASE_REL/train_expert/${MODEL_FLAG}_1xs_${VARIANT_TAG}/seed${SEED} && "
        echo "[PHASE] EXPERT trained inside the GEN job (EXPERT_IN_GEN=1)"
    elif [ -n "$CHECKPOINT_TAG" ]; then
        gen_dep="$EXTRA_GEN_DEP"
        echo "[PHASE] EXPERT skipped: reusing out/checkpoints/${MODEL_FLAG}_1xs_${CHECKPOINT_TAG}/seed${SEED}"
    else
        EXPERT_JOBS=("python run_experiment.py $EXP_BASE_REL/train_expert/${MODEL_FLAG}_1xs_${VARIANT_TAG}/seed${SEED}|${VARIANT_TAG}_expert_${MODEL_FLAG}_seed${SEED}")
        TIME_PER_TASK="$EXPERT_TIME"
        submit_job_pool_slurm EXPERT_JOBS "${VARIANT_TAG}_expert" "" || exit 1
        expert_barrier=$(submit_barrier_slurm "${VARIANT_TAG}_barrier_expert" "afterok:$(join_job_ids "${SUBMITTED_JOB_IDS[@]}")") || exit 1
        gen_dep="afterok:$expert_barrier"
        [ -n "$EXTRA_GEN_DEP" ] && gen_dep="$gen_dep:${EXTRA_GEN_DEP#afterok:}"
        echo "[PHASE] EXPERT submitted -> barrier $expert_barrier"
    fi

    if [ "$GEN_GROUP" = "1" ]; then
        _fed="python -m modules.generate_labels_trigger_joint.gen_configs --deploy-federated --trigger-type $TRIGGER_TYPE --exp-base-tag $VARIANT_TAG --model-flag $MODEL_FLAG --dataset $DATASET --seed $SEED --budgets '$BUDGETS_SINGLE' --deploy-num-poisoned $DEPLOY_NUM_POISONED --deploy-num-honests $DEPLOY_NUM_HONESTS --deploy-agg-method $DEPLOY_AGG_METHOD"
        [ "$SPLIT_BATCH" = "1" ] && _fed+=" --split-batch-across-workers"
        [ -n "$CHECKPOINT_TAG" ] && _fed+=" --checkpoint-tag $CHECKPOINT_TAG"
        [ -n "$SOURCE_LABEL" ] && _fed+=" --source-label $SOURCE_LABEL"
        [ -n "$TARGET_LABEL" ] && _fed+=" --target-label $TARGET_LABEL"
        _viz="python scripts/show_results/visualize_trigger.py --exp-base experiments/$EXP_BASE_REL --model-flag $MODEL_FLAG --dataset $DATASET --seed $SEED --trigger-type $TRIGGER_TYPE --out experiments/$CELL_REL/gen_labels_trigger_joint/trigger_preview.png"
        GEN_SUFFIX=" && python run_experiment.py $CELL_REL/select_flips && $_fed && python run_experiment.py $FED_DEPLOY_REL/select_flips; ($_viz; true)"
        echo "[PHASE] flips (centralized + federated) and viz grouped inside the GEN job"
    fi
    GEN_JOBS=("${GEN_PREFIX}python run_experiment.py $CELL_REL/gen_labels_trigger_joint${GEN_SUFFIX}|${VARIANT_TAG}_gen_${MODEL_FLAG}_${DATASET}_seed${SEED}")
    TIME_PER_TASK="$GEN_TIME"
    submit_job_pool_slurm GEN_JOBS "${VARIANT_TAG}_gen" "$gen_dep" || exit 1
    if [ "$GEN_GROUP" = "1" ] && [ "$GEN_ONLY" = "1" ]; then
        echo "[DONE] GEN_GROUP=1: single grouped job submitted (id ${SUBMITTED_JOB_IDS[*]})."
        exit 0
    fi
    gen_barrier=$(submit_barrier_slurm "${VARIANT_TAG}_barrier_gen" "afterok:$(join_job_ids "${SUBMITTED_JOB_IDS[@]}")") || exit 1
    echo "[PHASE] GEN submitted -> barrier $gen_barrier"
    GEN_BARRIER_DEP="afterok:$gen_barrier"
fi

# ---------------------------------------------------------------------------
# Side job: automatic trigger visualization, right after GEN -- doesn't
# block/gate either branch below, just runs off gen_barrier in parallel.
# ---------------------------------------------------------------------------
if [ "$CEN_ONLY" != "1" ]; then
VIZ_OUT="$CELL_REL/gen_labels_trigger_joint/trigger_preview.png"
viz_cmd="python scripts/show_results/visualize_trigger.py --exp-base experiments/$EXP_BASE_REL"
viz_cmd+=" --model-flag $MODEL_FLAG --dataset $DATASET --seed $SEED --trigger-type $TRIGGER_TYPE"
viz_cmd+=" --out experiments/$VIZ_OUT"
VIZ_JOBS=("$viz_cmd|${VARIANT_TAG}_viz_${MODEL_FLAG}_${DATASET}_seed${SEED}")
TIME_PER_TASK="00:05:00"
GPUS_PER_TASK=0 CPUS_PER_TASK=2 MEM_PER_TASK=4G submit_job_pool_slurm VIZ_JOBS "${VARIANT_TAG}_viz" "$GEN_BARRIER_DEP" || exit 1
echo "[PHASE] trigger visualization submitted -> will land at experiments/$VIZ_OUT"
if [ "$GEN_ONLY" = "1" ]; then
    echo "[DONE] GEN_ONLY=1: GEN + visualization submitted, no flips/user jobs (resubmit with SKIP_GEN=1 once the trigger is screened)."
    exit 0
fi
fi

# ---------------------------------------------------------------------------
# Branch A: centralized (1 poisoned / 0 honest, mean -- a no-op aggregator)
# ---------------------------------------------------------------------------
if [ "$SKIP_CENTRALIZED" = "1" ]; then
    echo "[PHASE] CENTRALIZED branch skipped (SKIP_CENTRALIZED=1)"
else
    CEN_FLIPS_JOBS=("python run_experiment.py $CELL_REL/select_flips|${VARIANT_TAG}_cen_flips_${MODEL_FLAG}_${DATASET}_seed${SEED}")
    TIME_PER_TASK="$FLIPS_TIME"
    GPUS_PER_TASK=0 submit_job_pool_slurm CEN_FLIPS_JOBS "${VARIANT_TAG}_cen_flips" "$GEN_BARRIER_DEP" || exit 1
    cen_flips_barrier=$(submit_barrier_slurm "${VARIANT_TAG}_barrier_cen_flips" "afterok:$(join_job_ids "${SUBMITTED_JOB_IDS[@]}")") || exit 1
    echo "[PHASE] CENTRALIZED FLIPS submitted -> barrier $cen_flips_barrier"

    CEN_USER_JOBS=()
    for budget in $BUDGETS_SINGLE; do
        CEN_USER_JOBS+=("python run_experiment.py $CELL_REL/train_user_${budget}|${VARIANT_TAG}_cen_user_${MODEL_FLAG}_${DATASET}_seed${SEED}_${budget}")
    done
    TIME_PER_TASK="$USER_TIME"
    submit_job_pool_slurm CEN_USER_JOBS "${VARIANT_TAG}_cen_user_seed${SEED}" "afterok:$cen_flips_barrier" || exit 1
    echo "[PHASE] CENTRALIZED USER submitted (${#CEN_USER_JOBS[@]} jobs)."
fi
[ "$CEN_ONLY" = "1" ] && { echo "[DONE] CEN_ONLY=1: centralized branch only."; exit 0; }

# ---------------------------------------------------------------------------
# Branch B: federated deploy (multikrum, 3vs7 by default) of the SAME trigger.
# FED_GEN only writes federated_select_flips/federated_train_user once GEN's
# trigger .pt exists -- hence its own job, depending on gen_barrier, not run
# at submission time (the trigger doesn't exist yet on the login node).
# ---------------------------------------------------------------------------
fed_gen_cmd="python -m modules.generate_labels_trigger_joint.gen_configs --deploy-federated"
fed_gen_cmd+=" --trigger-type $TRIGGER_TYPE --exp-base-tag $VARIANT_TAG --model-flag $MODEL_FLAG --dataset $DATASET --seed $SEED"
fed_gen_cmd+=" --budgets '$BUDGETS_SINGLE' --deploy-num-poisoned $DEPLOY_NUM_POISONED"
fed_gen_cmd+=" --deploy-num-honests $DEPLOY_NUM_HONESTS --deploy-agg-method $DEPLOY_AGG_METHOD"
[ "$SPLIT_BATCH" = "1" ] && fed_gen_cmd+=" --split-batch-across-workers"
[ -n "$CHECKPOINT_TAG" ] && fed_gen_cmd+=" --checkpoint-tag $CHECKPOINT_TAG"
[ -n "$SOURCE_LABEL" ] && fed_gen_cmd+=" --source-label $SOURCE_LABEL"
[ -n "$TARGET_LABEL" ] && fed_gen_cmd+=" --target-label $TARGET_LABEL"
FED_GEN_JOBS=("$fed_gen_cmd|${VARIANT_TAG}_fed_gen_${MODEL_FLAG}_${DATASET}_seed${SEED}")
TIME_PER_TASK="$GEN_CONFIGS_TIME"
GPUS_PER_TASK=0 CPUS_PER_TASK=2 MEM_PER_TASK=4G submit_job_pool_slurm FED_GEN_JOBS "${VARIANT_TAG}_fed_gen" "$GEN_BARRIER_DEP" || exit 1
fed_gen_barrier=$(submit_barrier_slurm "${VARIANT_TAG}_barrier_fed_gen" "afterok:$(join_job_ids "${SUBMITTED_JOB_IDS[@]}")") || exit 1
echo "[PHASE] FED_GEN submitted -> barrier $fed_gen_barrier"

FED_FLIPS_JOBS=("python run_experiment.py $FED_DEPLOY_REL/select_flips|${VARIANT_TAG}_fed_flips_${MODEL_FLAG}_${DATASET}_seed${SEED}")
TIME_PER_TASK="$FLIPS_TIME"
GPUS_PER_TASK=0 submit_job_pool_slurm FED_FLIPS_JOBS "${VARIANT_TAG}_fed_flips" "afterok:$fed_gen_barrier" || exit 1
fed_flips_barrier=$(submit_barrier_slurm "${VARIANT_TAG}_barrier_fed_flips" "afterok:$(join_job_ids "${SUBMITTED_JOB_IDS[@]}")") || exit 1
echo "[PHASE] FEDERATED FLIPS submitted -> barrier $fed_flips_barrier"

FED_USER_JOBS=()
for budget in $BUDGETS_SINGLE; do
    FED_USER_JOBS+=("python run_experiment.py $FED_DEPLOY_REL/train_user_${budget}|${VARIANT_TAG}_fed_user_${MODEL_FLAG}_${DATASET}_seed${SEED}_${budget}")
done
TIME_PER_TASK="$USER_TIME"
submit_job_pool_slurm FED_USER_JOBS "${VARIANT_TAG}_fed_user_seed${SEED}" "afterok:$fed_flips_barrier" || exit 1
echo "[PHASE] FEDERATED USER submitted (${#FED_USER_JOBS[@]} jobs)."

echo "[DONE] $TRIGGER_TYPE least-constrained campaign submitted: centralized AND federated ($DEPLOY_AGG_METHOD) branches both queued off the same trigger."
echo "[COMPARE] once finished, compare:"
echo "  trigger visual: experiments/$VIZ_OUT (ready right after GEN, before either branch finishes)"
for budget in $BUDGETS_SINGLE; do
    echo "  centralized: experiments/$CELL_REL/train_user_${budget}/logs/federated_train_user_metrics.json"
    echo "  federated:   experiments/$FED_DEPLOY_REL/train_user_${budget}/logs/federated_train_user_metrics.json"
done
