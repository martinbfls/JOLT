#!/bin/bash
###
# sweep_clean_regularization_slurm.sh
#
# E4 + tone-curve trigger with the GEN regularizer L_clean = -CE(clean_expert(triggered batch), y),
# at several weights lambda_clean, each deployed federated (multikrum 3vs7) on every budget.
#
# Every cell REUSES the reference cell's poisoned expert (CHECKPOINT_TAG=$REF_TAG) and its `seed`,
# so a cell differs from the reference by lambda_clean only; the reference is the lambda_clean=0 point.
#
#   CLEAN EXPERT (train_expert, budget = 0, once per seed)
#        |  final_model.pth on the shared NFS path (readable from any machine)
#        +--> per lambda_clean: GEN (E4 + tone) -> FED_GEN -> FEDERATED FLIPS -> FEDERATED USER x budgets
#
# No centralized branch (SKIP_CENTRALIZED=1). The GEN jobs go to the machines holding the reference
# expert (checkpoint affinity), the clean expert to any machine.
#
# DRY_RUN defaults to 1: only configs are (re)written and the plan printed, nothing is submitted.
#   ./orchestrate_slurm/sweep_clean_regularization_slurm.sh                    # preview
#   DRY_RUN=0 EXECUTOR=nfs NFS_MACHINES_FILE=... ./orchestrate_slurm/sweep_clean_regularization_slurm.sh
###

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export BASE_DIR
cd "$BASE_DIR"

DRY_RUN="${DRY_RUN:-1}"
# DOWNSTREAM_ONLY=1: the clean expert and the GEN already ran -- resubmit only viz/FED_GEN/flips/users.
DOWNSTREAM_ONLY="${DOWNSTREAM_ONLY:-0}"
# CLEAN_LOSS_CAPS="1 2.3 5": one cell per (lambda_clean, cap), L_clean = -mean(min(CE_i, cap)); empty = plain -CE.
# REUSE_CLEAN_EXPERT=1: the healthy expert already trained (shared final_model.pth): do not retrain it.
read -ra CAPS <<< "${CLEAN_LOSS_CAPS:-}"
[ ${#CAPS[@]} -eq 0 ] && CAPS=("")
REUSE_CLEAN_EXPERT="${REUSE_CLEAN_EXPERT:-0}"
# NEW_EXPERT=1 (e.g. on a cluster that does not hold the reference expert): train ONE poisoned expert (tag EXPERT_TAG)
# and ONE healthy expert here, shared by every cell, instead of reusing the reference's. Same epochs/schedule and the
# same rng seed (RNG_SEED, default = the reference's), but a retrained expert is not bit-identical to the reference's,
# so the new cells are only comparable to a lambda_clean=0 cell rerun with the same experts.
NEW_EXPERT="${NEW_EXPERT:-0}"
REF_TAG="${REF_TAG:-hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone}"
read -ra LAMBDAS <<< "${LAMBDA_CLEAN_VALUES:-0.01 0.1 1}"
read -ra SEEDS_ARR <<< "${SEEDS:-0}"
MODEL_FLAG="${MODEL_FLAG:-r32p}"
DATASET="${DATASET:-cifar}"
BUDGETS_ALL="${BUDGETS:-0 150 300 500 1000 2000 2500 5000}"
CLEAN_TAG="${CLEAN_TAG:-${REF_TAG}_clean_expert}"
EXPERT_TAG="${EXPERT_TAG:-${REF_TAG}_newexpert}"
# distinct names from the cells of the same lambda/cap trained on the reference expert (avoids any clash if results are copied)
[ "$NEW_EXPERT" = "1" ] && [ -z "${CLEAN_TAG_SET:-}" ] && CLEAN_TAG="${EXPERT_TAG}_clean"
# NEW_EXPERT=1: suffix of the cell tags (e.g. "_newexp2" with EXPERT_TAG=${REF_TAG}_newexpert2, so a second set of
# retrained experts never overwrites the first). LPIPS_VALUES="0 0.1": one cell per lambda_lpips (tag "_lpips0p1" when > 0).
NEW_EXPERT_SUFFIX="${NEW_EXPERT_SUFFIX:-_newexp}"
read -ra LPIPS_ARR <<< "${LPIPS_VALUES:-0}"
lpips_tag() { awk -v x="$1" 'BEGIN{exit !(x>0)}' && echo "_lpips$(sanitize "$1")"; true; }
CKPT_TAG="$REF_TAG"
[ "$NEW_EXPERT" = "1" ] && CKPT_TAG="$EXPERT_TAG"

sanitize() { echo "$1" | tr '.' 'p' | tr -d '-'; }

# Settings of the reference cell (read off its generated configs; gen_configs.py defaults cover the rest,
# checked by diffing the generated GEN config against the reference's).
export TRIGGER_TYPE=hybrid EPSILON=0.0627 WARP_S=2.0 WARP_K=8
export LAMBDA_BD=1.0 LAMBDA_JOINT=1.0 LAMBDA_LPIPS=0.0
export PHOTO_CONTRAST=0.1 PHOTO_BRIGHTNESS=0.03 PHOTO_LOCAL_CONTRAST=0.1 PHOTO_LOCAL_BRIGHTNESS=0.03
# TONE_BUDGET=0: E4 without the tone curve (cells tagged "_notone"); default 0.04 = the reference E4 + tone.
export COLOR_MIX=0.025 KERNEL_BUDGET=0.15 TONE_BUDGET="${TONE_BUDGET:-0.04}"
tone_tag() { awk -v x="$TONE_BUDGET" 'BEGIN{exit !(x==0)}' && echo "_notone"; true; }
export EXPERT_EPOCHS=20 EXPERT_MILESTONES="7 15"

REF_BASE="experiments/federated_experiments/threat_model_direct_trigger_joint_${REF_TAG}"
CLEAN_BASE="experiments/federated_experiments/threat_model_direct_trigger_joint_${CLEAN_TAG}"

echo "[SWEEP] reference=$REF_TAG  lambda_clean: ${LAMBDAS[*]}  seeds: ${SEEDS_ARR[*]}  budgets: $BUDGETS_ALL"
echo "[SWEEP] federated multikrum 3vs7 only; DRY_RUN=$DRY_RUN"

# sweep_clean_regularization needs the reference cell's own seed and its poisoned expert's config
if [ "$NEW_EXPERT" != "1" ]; then
for seed in "${SEEDS_ARR[@]}"; do
    ref_cfg="$REF_BASE/$MODEL_FLAG/$DATASET/1vs0/mean/seed$seed/gen_labels_trigger_joint/config.toml"
    [ -f "$ref_cfg" ] || { echo "[ABORT] reference GEN config missing: $ref_cfg" >&2; exit 1; }
done
fi

if [ "$DRY_RUN" != "1" ]; then
    # shellcheck source=slurm_lib.sh
    source "$SCRIPT_DIR/slurm_lib.sh"
    preflight_slurm || exit 1
fi

# Python cannot run on the login node: gen_configs runs on a compute node through srun, as in
# run_warp_test_vs_multikrum_slurm.sh. slurm_lib.sh is only sourced when DRY_RUN=0, hence its defaults here.
run_gen_configs_on_compute_node() {
    srun -A "${SLURM_ACCOUNT:-power}" -p "${SLURM_PARTITION:-rtx6k}" \
        --cpus-per-task=2 --mem=4G --time="${GEN_CONFIGS_TIME:-00:10:00}" \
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
        ' "$BASE_DIR" "${CONDA_ENV:-$BASE_DIR/envs/flip_x86_64}" "$@"
}

for seed in "${SEEDS_ARR[@]}"; do
    if [ "$NEW_EXPERT" = "1" ]; then
        rng_seed="${RNG_SEED:-949338247}"
    else
        ref_cfg="$REF_BASE/$MODEL_FLAG/$DATASET/1vs0/mean/seed$seed/gen_labels_trigger_joint/config.toml"
        rng_seed=$(sed -n 's/^seed = \([0-9]*\)$/\1/p' "$ref_cfg" | head -1)
        [ -n "$rng_seed" ] || { echo "[ABORT] no seed in $ref_cfg" >&2; exit 1; }
    fi
    echo "[SWEEP] seed $seed: rng seed $rng_seed (NEW_EXPERT=$NEW_EXPERT, poisoned expert tag: $CKPT_TAG)"
    # REUSE_CLEAN_EXPERT=1 / DOWNSTREAM_ONLY=1: both experts already ran, never rewrite the poisoned expert's config
    if [ "$NEW_EXPERT" = "1" ] && [ "$DRY_RUN" != "1" ] && [ "$REUSE_CLEAN_EXPERT" != "1" ] && [ "$DOWNSTREAM_ONLY" != "1" ]; then
        # config of the shared poisoned expert (the GEN/user configs written next to it are never used)
        run_gen_configs_on_compute_node --single-cell --exp-base-tag "$EXPERT_TAG" \
            --model-flag "$MODEL_FLAG" --dataset "$DATASET" --seed "$seed" --budgets 0 \
            --expert-epochs "$EXPERT_EPOCHS" --expert-milestones $EXPERT_MILESTONES --rng-seed "$rng_seed" >/dev/null \
            || { echo "[ABORT] could not write the poisoned expert config" >&2; exit 1; }
    fi

    # 1. the healthy expert: config now, one train_expert job
    gen_clean=(run_gen_configs_on_compute_node --clean-expert-cell
               --exp-base-tag "$CLEAN_TAG" --model-flag "$MODEL_FLAG" --dataset "$DATASET" --seed "$seed"
               --expert-epochs "$EXPERT_EPOCHS" --expert-milestones $EXPERT_MILESTONES --rng-seed "$rng_seed")
    [ "$DRY_RUN" = "1" ] && gen_clean+=(--dry-run)
    if [ "$DOWNSTREAM_ONLY" = "1" ] || [ "$REUSE_CLEAN_EXPERT" = "1" ]; then
        gen_clean+=(--dry-run)   # path only, never rewrite the config of an expert that already ran
    fi
    clean_out=$("${gen_clean[@]}")
    echo "$clean_out"
    clean_model_path=$(sed -n 's/^final_model.pth: //p' <<< "$clean_out")

    extra_dep=""
    if [ "$DOWNSTREAM_ONLY" = "1" ]; then
        echo "[SWEEP] DOWNSTREAM_ONLY: clean expert and GEN not resubmitted"
    elif [ "$REUSE_CLEAN_EXPERT" = "1" ]; then
        [ -f "$clean_model_path" ] || { echo "[ABORT] REUSE_CLEAN_EXPERT=1 but $clean_model_path is missing" >&2; exit 1; }
        echo "[SWEEP] reusing the clean expert: $clean_model_path"
    elif [ "$DRY_RUN" != "1" ]; then
        CLEAN_JOBS=("python run_experiment.py federated_experiments/threat_model_direct_trigger_joint_${CLEAN_TAG}/train_expert/${MODEL_FLAG}_clean_${CLEAN_TAG}/seed${seed}|${CLEAN_TAG}_expert_${MODEL_FLAG}_seed${seed}")
        [ "$NEW_EXPERT" = "1" ] && CLEAN_JOBS+=("python run_experiment.py federated_experiments/threat_model_direct_trigger_joint_${EXPERT_TAG}/train_expert/${MODEL_FLAG}_1xs_${EXPERT_TAG}/seed${seed}|${EXPERT_TAG}_expert_${MODEL_FLAG}_seed${seed}")
        TIME_PER_TASK="${EXPERT_TIME:-0-02:00:00}"
        submit_job_pool_slurm CLEAN_JOBS "${CLEAN_TAG}_expert_seed${seed}" "" || exit 1
        clean_barrier=$(submit_barrier_slurm "${CLEAN_TAG}_barrier_expert_seed${seed}" "afterok:$(join_job_ids "${SUBMITTED_JOB_IDS[@]}")") || exit 1
        extra_dep="afterok:$clean_barrier"
        echo "[SWEEP] clean expert submitted -> barrier $clean_barrier"
    else
        echo "[SWEEP] DRY_RUN: would submit the clean expert job${NEW_EXPERT:+ (and, if NEW_EXPERT=1, the poisoned expert job)}, then the GEN cells below behind their barrier"
    fi

    # 2. one cell per lambda_clean
    for lam in "${LAMBDAS[@]}"; do
      for cap in "${CAPS[@]}"; do
      for lp in "${LPIPS_ARR[@]}"; do
        tag="${REF_TAG}_clean$(sanitize "$lam")"
        [ -n "$cap" ] && tag="${tag}_cap$(sanitize "$cap")"
        tag="${tag}$(lpips_tag "$lp")$(tone_tag)"
        [ "$NEW_EXPERT" = "1" ] && tag="${tag}${NEW_EXPERT_SUFFIX}"
        echo "[SWEEP] cell lambda_clean=$lam cap=${cap:-none} lambda_lpips=$lp seed=$seed -> VARIANT_TAG=$tag"
        VARIANT_TAG="$tag" CHECKPOINT_TAG="$CKPT_TAG" SEED="$seed" RNG_SEED="$rng_seed" LAMBDA_LPIPS="$lp" \
        LAMBDA_CLEAN="$lam" CLEAN_LOSS_CAP="$cap" CLEAN_EXPERT_PATH="$clean_model_path" EXTRA_GEN_DEP="$extra_dep" SKIP_GEN="$DOWNSTREAM_ONLY" \
        GEN_ONLY="${GEN_ONLY:-0}" SKIP_CENTRALIZED=1 BUDGETS="$BUDGETS_ALL" DRY_RUN="$DRY_RUN" \
        MODEL_FLAG="$MODEL_FLAG" DATASET="$DATASET" \
            "$SCRIPT_DIR/run_warp_test_vs_multikrum_slurm.sh"
      done
      done
    done
done

echo "[SWEEP] done (DRY_RUN=$DRY_RUN). Results, per cell and budget:"
for lam in "${LAMBDAS[@]}"; do
  for cap in "${CAPS[@]}"; do
  for lp in "${LPIPS_ARR[@]}"; do
    t="${REF_TAG}_clean$(sanitize "$lam")"; [ -n "$cap" ] && t="${t}_cap$(sanitize "$cap")"; t="${t}$(lpips_tag "$lp")$(tone_tag)"; [ "$NEW_EXPERT" = "1" ] && t="${t}${NEW_EXPERT_SUFFIX}"
    echo "  experiments/federated_experiments/threat_model_direct_trigger_joint_${t}/$MODEL_FLAG/$DATASET/1vs0/mean/seed<S>/multikrum_3vs7/train_user_<budget>/logs/federated_train_user_metrics.json"
  done
  done
done
echo "  reference: $REF_BASE/.../multikrum_3vs7/train_user_<budget>/logs/federated_train_user_metrics.json"
