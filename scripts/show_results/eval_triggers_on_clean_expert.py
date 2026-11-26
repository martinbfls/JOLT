#!/usr/bin/env python3
"""Read-only inference: does each generated trigger still work on a CLEAN expert?

For every cell (a generate_labels_trigger_joint output), applies its final trigger to the test images of the
source class and measures, on the healthy expert (train_expert with budget = 0, its final_model.pth):
  asr_clean_expert : share classified as the target class        (L_clean is meant to push it to ~0)
  ce_target        : mean cross-entropy of the target class     (what L_clean maximizes; ln 10 = 2.3 is chance)
plus two controls: the CTA of the clean expert and the share of the same source images, WITHOUT trigger,
classified as the target class (the natural confusion rate).

Same pipeline as the training/ASR code (pick_poisoner_for_trigger + get_matching_datasets + clf_eval), nothing
is written but the output files. Needs a GPU (load_model puts the ResNet on cuda), run from the repo root.

  python scripts/show_results/eval_triggers_on_clean_expert.py --clean-expert <final_model.pth> --out <file.json>
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules.base_utils.datasets import get_matching_datasets, pick_poisoner_for_trigger  # noqa: E402
from modules.base_utils.util import clf_eval, load_model  # noqa: E402

REF = "hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone"
SUFFIXES = [
    ("reference", ""),
    ("lam0.01 nocap", "_clean0p01"), ("lam0.1 nocap", "_clean0p1"), ("lam1 nocap", "_clean1"),
    ("lam0.01 c1", "_clean0p01_cap1"), ("lam0.01 c2.3", "_clean0p01_cap2p3"),
    ("lam0.05 c1", "_clean0p05_cap1"), ("lam0.05 c2.3", "_clean0p05_cap2p3"), ("lam0.05 c5", "_clean0p05_cap5"),
    ("lam0.1 c1", "_clean0p1_cap1"), ("lam0.1 c2.3", "_clean0p1_cap2p3"), ("lam0.1 c5", "_clean0p1_cap5"),
]


def trigger_path(base, suffix, model, dataset, seed):
    cell = Path(base) / f"threat_model_direct_trigger_joint_{REF}{suffix}" / model / dataset / "1vs0/mean" / f"seed{seed}"
    return cell / "gen_labels_trigger_joint/trigger" / f"opt_trig_direct_joint_stripe_{model}_{dataset}_1vs0.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-expert", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp-base", default="experiments/federated_experiments")
    ap.add_argument("--model", default="r32p")
    ap.add_argument("--dataset", default="cifar")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-label", type=int, default=9)
    ap.add_argument("--target-label", type=int, default=4)
    ap.add_argument("--cells", default=None,
                    help="comma-separated tag suffixes to evaluate instead of the 12 built-in cells (e.g. _clean0p07_cap3,_clean0p15_cap7); the reference is always added")
    a = ap.parse_args()

    model = load_model(a.model, 10)
    model.load_state_dict(torch.load(a.clean_expert, map_location="cuda"))
    model.eval()

    results, control_done = [], False
    controls = {}
    cells = SUFFIXES if a.cells is None else [("reference", "")] + [(s.strip("_").replace("clean", "lam", 1), s) for s in a.cells.split(",") if s]
    for name, suffix in cells:
        path = trigger_path(a.exp_base, suffix, a.model, a.dataset, a.seed)
        row = {"cell": name, "trigger": str(path)}
        if not path.exists():
            row["error"] = "trigger missing"
            results.append(row)
            print(f"{name:14s} trigger missing", flush=True)
            continue
        try:
            poisoner = pick_poisoner_for_trigger(a.dataset, a.target_label, str(path))
            _, _, test, poison_test, _ = get_matching_datasets(a.dataset, poisoner, a.source_label)
            asr, ce = clf_eval(model, poison_test.poison_dataset)
            row.update(asr_clean_expert=100 * asr, ce_target=float(ce))
            if not control_done:
                cta = clf_eval(model, test)[0]
                xs = torch.stack([x for x, y in ((test[i][0], test[i][1]) for i in range(len(test))) if int(y) == a.source_label])
                nat = clf_eval(model, TensorDataset(xs, torch.full((len(xs),), a.target_label, dtype=torch.long)))
                controls = {"cta_clean_expert": 100 * cta, "no_trigger_pred_target": 100 * nat[0], "no_trigger_ce_target": float(nat[1]),
                            "n_source_images": len(xs)}
                control_done = True
                print("controls:", controls, flush=True)
        except Exception as e:  # keep going: one broken cell must not hide the others
            row["error"] = repr(e)
        results.append(row)
        print(f"{name:14s} " + (row.get("error") or f"ASR on clean expert {row['asr_clean_expert']:5.1f} %   CE(target) {row['ce_target']:.3f}"), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"controls": controls, "cells": results}, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
