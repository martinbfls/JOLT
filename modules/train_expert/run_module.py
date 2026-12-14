"""
Trains an expert model on a traditionally backdoored dataset.
"""

from pathlib import Path
import random
import sys
import time as _time

import numpy as np
import torch

from modules.train_expert.utils import checkpoint_callback
from modules.base_utils.datasets import (
    get_matching_datasets,
    get_n_classes,
    pick_poisoner,
)
from modules.base_utils.util import (
    extract_toml,
    load_model,
    clf_eval,
    mini_train,
    get_train_info,
    needs_big_ims,
    slurmify_path,
    local_storage_path,
)
from modules.base_utils.experiment_tracker import ExperimentTracker


def run(experiment_name, module_name, **kwargs):
    """
    Runs expert training and saves trajectory.

    :param experiment_name: Name of the experiment in configuration.
    :param module_name: Name of the module in configuration.
    :param kwargs: Additional arguments (such as slurm id).
    """

    slurm_id = kwargs.get("slurm_id", None)
    args = extract_toml(experiment_name, module_name)
    tracker = ExperimentTracker(experiment_name, module_name, args, slurm_id=slurm_id, x_label="Epoch")
    tracker.add_plot_group("cta_asr", ["cta", "asr"], ylabel="Accuracy (%)")

    model_flag = args["model"]
    dataset_flag = args["dataset"]
    train_flag = args["trainer"]
    poisoner_flag = args["poisoner"]
    delta = args.get("delta", None)
    clean_label = args["source_label"]
    target_label = args["target_label"]
    ckpt_iters = args.get("checkpoint_iters")
    train_pct = args.get("train_pct", 1.0)
    batch_size = args.get("batch_size", None)
    epochs = args.get("epochs", None)
    optim_kwargs = args.get("optim_kwargs", {})
    scheduler_kwargs = args.get("scheduler_kwargs", {})
    grad_clip = args.get("grad_clip", None)
    output_dir = local_storage_path(slurmify_path(args["output_dir"], slurm_id))
    budget = args.get("budget", None)
    seed = args.get("seed", None)
    track_eval = args.get("track_eval", True)
    final_model_path = args.get("final_model_path", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if slurm_id is None:
        slurm_id = "{}"

    print("Building datasets...")
    big_ims = needs_big_ims(model_flag)
    poisoner = pick_poisoner(poisoner_flag, dataset_flag, target_label, delta=delta)
    poison_train, _, test, poison_test, _ = get_matching_datasets(
        dataset_flag,
        poisoner,
        clean_label,
        train_pct=train_pct,
        big=big_ims,
        budget=budget,
    )

    print("Training expert model...")
    n_classes = get_n_classes(dataset_flag)
    model = load_model(model_flag, n_classes)
    batch_size, epochs, opt, lr_scheduler = get_train_info(
        model.parameters(),
        train_flag,
        batch_size=batch_size,
        epochs=epochs,
        optim_kwargs=optim_kwargs,
        scheduler_kwargs=scheduler_kwargs,
    )

    print(f"[DIAG train_expert] epochs={epochs}", flush=True)
    print(f"[DIAG train_expert] n_train={len(poison_train)}", flush=True)
    print(f"[DIAG train_expert] n_test={len(test) if test else None}", flush=True)
    print(f"[DIAG train_expert] batch_size={batch_size}", flush=True)
    _t0 = _time.time()

    # Per-epoch CTA/ASR (tracked, see track_eval); the final evaluation below is what gets reported.
    mini_train(
        model=model,
        train_data=poison_train,
        test_data=[test, poison_test.poison_dataset] if track_eval else None,
        batch_size=batch_size,
        opt=opt,
        scheduler=lr_scheduler,
        epochs=epochs,
        grad_clip=grad_clip,
        callback=lambda m, o, e, i: checkpoint_callback(
            m, o, e, i, ckpt_iters, output_dir
        ),
        epoch_callback=tracker.epoch_callback(),
    )

    # The last state of the run, for consumers that need one finished model rather than the
    # trajectory's checkpoints (e.g. generate_labels_trigger_joint's clean_expert_path).
    torch.save(model.state_dict(), Path(output_dir) / "final_model.pth")
    # Optional extra copy on a path read as-is (not machine-local): lets a job on ANY machine load
    # this model, whereas output_dir may live on the one machine that trained it.
    if final_model_path is not None:
        Path(final_model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), final_model_path)

    print(f"[DIAG train_expert] done in {_time.time()-_t0:.1f}s", flush=True)

    print("Evaluating...")
    clean_test_acc = clf_eval(model, test)[0]
    poison_test_acc = clf_eval(model, poison_test.poison_dataset)[0]
    print(f"{clean_test_acc=}")
    print(f"{poison_test_acc=}")

    tracker.finalize()


if __name__ == "__main__":
    experiment_name, module_name = sys.argv[1], sys.argv[2]
    run(experiment_name, module_name)
