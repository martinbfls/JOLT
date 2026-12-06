# Break-point campaign ("brk") — preliminary results

Exported on 2026-12-06 from the copies of the cluster results (rdhpc and the Polytechnique student machines). The campaign is **not finished**:
see the status table. Everything here is small (CSV, triggers, previews, SVG figures); the flipped labels, checkpoints and full logs stay on rdhpc
(`/shared/data1/Projects/DLWP/j1067582/martin/JOLT/experiments/federated_experiments/`, same relative paths as `run_dir` / `cell` below).

## The campaign

* **Trigger**: `hybrid` (additive δ + warp + photometric parts), ε = 0.0627, `warp_s` 2, `warp_k` 16, λ_lpips 3, no `L_clean` regulariser,
  source class 9 → target class 4, poisoned expert of 20 epochs (milestones 7, 15; `newexpert2`).
* **Trigger budget divisor** (`trigger_divisor`, ÷1 … ÷6): every budget of the trigger (ε, warp, photometric, affine…) is divided by it.
  ÷1 is the reference trigger, higher = more discreet. The exact GEN settings of every trigger are in its `gen_config.toml`.
* **Trigger seed** (`trigger_seed`, 0 … 4): GEN random seed 949338247 + seed. The training runs themselves all use `seed0`.
* **Deployments**: `centralized` (1 poisoned user), and federated 3 poisoned vs 7 honest users with `mean`, `trmean`, `krum`, `multikrum` aggregation.
* **Flipped labels** (`flipped_labels`): 0, 10, 50, 100, 150, 300, 1000, 2000, 5000.
* **Models × data**: ResNet-32 (`r32p`), ConvNeXt-micro (`convnext_micro`), ResNet-20 (`r20p`; called `r20` on rdhpc) × CIFAR-10, SVHN.
* Cell names: `hybrid_brk_f<divisor>_r<seed>[_<model>_<data>]_newexp2`, except ÷1 seed 0 of ResNet-32: `hybrid_expr7hr_lpips3_newexp2` (CIFAR-10)
  and `hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_newexpert2_svhn` (SVHN).

## Status at export time

| Model / data | Triggers (GEN) | Training runs finished | per deployment |
|---|---|---|---|
| ResNet-32 / CIFAR-10 | 35 / 35 | 1575 / 1575 | centralized 315, mean 315, trmean 315, krum 315, multikrum 315 |
| ConvNeXt-micro / CIFAR-10 | 35 / 35 | 1570 / 1575 | centralized 315, mean 315, trmean 315, krum 315, multikrum 310 |
| ResNet-20 / CIFAR-10 | 35 / 35 | 771 / 1575 | centralized 312, mean 315, trmean 144 |
| ResNet-32 / SVHN | 35 / 35 | 0 / 1575 | – |
| ConvNeXt-micro / SVHN | 35 / 35 | 0 / 1575 | – |
| ResNet-20 / SVHN | 35 / 35 | 0 / 1575 | – |

## Files

* `runs.csv`: one row per finished training run: model, dataset, trigger divisor and seed, deployment, flipped labels, **final ASR and clean test
  accuracy (CTA) in %**, and the run folder (`run_dir`, relative to the JOLT repository).
* `triggers.csv`: one row per trigger, with measures from the end of its GEN: `lpips` (the LPIPS term of the GEN loss, not the full-test-set
  measure of `scripts/show_results/trigger_visibility.py`), ‖δ‖∞ and ‖δ‖₂ of the additive part, maximum warp displacement (px), ASR of the expert,
  and ASR / CTA of the expert retrained on the poisoned data.
* `triggers/<model>_<data>/div<divisor>_seed<seed>/`: the trigger itself (`opt_trig_direct_joint_stripe_*.pt`, load it with
  `scripts.show_results.trigger_visibility.load_trigger` and apply it with `modules.optimizing_trigger.utils.apply_trigger_raw`), the GEN config
  (`gen_config.toml`) and the preview saved by the GEN (`trigger_preview.png`; the GENs run on the student machines have none).
* `figures/<model>_<data>/`: the summary figures below (SVG). Same figures as the ones of 2 December, drawn from `runs.csv` / `triggers.csv`:
  * `triggers_seed<s>.svg`: clean image, then the poisoned image and the (normalised) additive δ for every divisor;
  * `asr_matrix_<deployment>.svg`: ASR (colour, bold) and CTA (small) for divisor × flipped labels, mean over the seeds then one matrix per seed;
  * `curves_asr.svg`, `curves_cta.svg`: ASR / CTA vs flipped labels, one line per divisor (mean ± sd, then per seed), one row per deployment;
  * `scatter_cta_vs_asr.svg`, `scatter_every_run.svg`: CTA vs ASR, colour = divisor, size = flipped labels.

They will be refreshed as the campaign goes on.

## Figures

### ResNet-32 / CIFAR-10

**triggers seed0**

![triggers_seed0.svg](figures/r32p_cifar/triggers_seed0.svg)

**triggers seed1**

![triggers_seed1.svg](figures/r32p_cifar/triggers_seed1.svg)

**triggers seed2**

![triggers_seed2.svg](figures/r32p_cifar/triggers_seed2.svg)

**triggers seed3**

![triggers_seed3.svg](figures/r32p_cifar/triggers_seed3.svg)

**triggers seed4**

![triggers_seed4.svg](figures/r32p_cifar/triggers_seed4.svg)

**asr matrix multikrum 3vs7**

![asr_matrix_multikrum_3vs7.svg](figures/r32p_cifar/asr_matrix_multikrum_3vs7.svg)

**asr matrix centralized**

![asr_matrix_centralized.svg](figures/r32p_cifar/asr_matrix_centralized.svg)

**asr matrix krum 3vs7**

![asr_matrix_krum_3vs7.svg](figures/r32p_cifar/asr_matrix_krum_3vs7.svg)

**asr matrix mean 3vs7**

![asr_matrix_mean_3vs7.svg](figures/r32p_cifar/asr_matrix_mean_3vs7.svg)

**asr matrix trmean 3vs7**

![asr_matrix_trmean_3vs7.svg](figures/r32p_cifar/asr_matrix_trmean_3vs7.svg)

**curves asr**

![curves_asr.svg](figures/r32p_cifar/curves_asr.svg)

**curves cta**

![curves_cta.svg](figures/r32p_cifar/curves_cta.svg)

**scatter cta vs asr**

![scatter_cta_vs_asr.svg](figures/r32p_cifar/scatter_cta_vs_asr.svg)

**scatter every run**

![scatter_every_run.svg](figures/r32p_cifar/scatter_every_run.svg)

### ConvNeXt-micro / CIFAR-10

**triggers seed0**

![triggers_seed0.svg](figures/convnext_micro_cifar/triggers_seed0.svg)

**triggers seed1**

![triggers_seed1.svg](figures/convnext_micro_cifar/triggers_seed1.svg)

**triggers seed2**

![triggers_seed2.svg](figures/convnext_micro_cifar/triggers_seed2.svg)

**triggers seed3**

![triggers_seed3.svg](figures/convnext_micro_cifar/triggers_seed3.svg)

**triggers seed4**

![triggers_seed4.svg](figures/convnext_micro_cifar/triggers_seed4.svg)

**asr matrix multikrum 3vs7**

![asr_matrix_multikrum_3vs7.svg](figures/convnext_micro_cifar/asr_matrix_multikrum_3vs7.svg)

**asr matrix centralized**

![asr_matrix_centralized.svg](figures/convnext_micro_cifar/asr_matrix_centralized.svg)

**asr matrix krum 3vs7**

![asr_matrix_krum_3vs7.svg](figures/convnext_micro_cifar/asr_matrix_krum_3vs7.svg)

**asr matrix mean 3vs7**

![asr_matrix_mean_3vs7.svg](figures/convnext_micro_cifar/asr_matrix_mean_3vs7.svg)

**asr matrix trmean 3vs7**

![asr_matrix_trmean_3vs7.svg](figures/convnext_micro_cifar/asr_matrix_trmean_3vs7.svg)

**curves asr**

![curves_asr.svg](figures/convnext_micro_cifar/curves_asr.svg)

**curves cta**

![curves_cta.svg](figures/convnext_micro_cifar/curves_cta.svg)

**scatter cta vs asr**

![scatter_cta_vs_asr.svg](figures/convnext_micro_cifar/scatter_cta_vs_asr.svg)

**scatter every run**

![scatter_every_run.svg](figures/convnext_micro_cifar/scatter_every_run.svg)

### ResNet-20 / CIFAR-10

**asr matrix centralized**

![asr_matrix_centralized.svg](figures/r20p_cifar/asr_matrix_centralized.svg)

**asr matrix mean 3vs7**

![asr_matrix_mean_3vs7.svg](figures/r20p_cifar/asr_matrix_mean_3vs7.svg)

**asr matrix trmean 3vs7**

![asr_matrix_trmean_3vs7.svg](figures/r20p_cifar/asr_matrix_trmean_3vs7.svg)

**curves asr**

![curves_asr.svg](figures/r20p_cifar/curves_asr.svg)

**curves cta**

![curves_cta.svg](figures/r20p_cifar/curves_cta.svg)

**scatter cta vs asr**

![scatter_cta_vs_asr.svg](figures/r20p_cifar/scatter_cta_vs_asr.svg)

**scatter every run**

![scatter_every_run.svg](figures/r20p_cifar/scatter_every_run.svg)

### ResNet-32 / SVHN

**triggers seed0**

![triggers_seed0.svg](figures/r32p_svhn/triggers_seed0.svg)

**triggers seed1**

![triggers_seed1.svg](figures/r32p_svhn/triggers_seed1.svg)

**triggers seed2**

![triggers_seed2.svg](figures/r32p_svhn/triggers_seed2.svg)

**triggers seed3**

![triggers_seed3.svg](figures/r32p_svhn/triggers_seed3.svg)

**triggers seed4**

![triggers_seed4.svg](figures/r32p_svhn/triggers_seed4.svg)

### ConvNeXt-micro / SVHN

**triggers seed0**

![triggers_seed0.svg](figures/convnext_micro_svhn/triggers_seed0.svg)

**triggers seed1**

![triggers_seed1.svg](figures/convnext_micro_svhn/triggers_seed1.svg)

**triggers seed2**

![triggers_seed2.svg](figures/convnext_micro_svhn/triggers_seed2.svg)

**triggers seed3**

![triggers_seed3.svg](figures/convnext_micro_svhn/triggers_seed3.svg)

**triggers seed4**

![triggers_seed4.svg](figures/convnext_micro_svhn/triggers_seed4.svg)

### ResNet-20 / SVHN

**triggers seed0**

![triggers_seed0.svg](figures/r20p_svhn/triggers_seed0.svg)

**triggers seed1**

![triggers_seed1.svg](figures/r20p_svhn/triggers_seed1.svg)

**triggers seed2**

![triggers_seed2.svg](figures/r20p_svhn/triggers_seed2.svg)

**triggers seed3**

![triggers_seed3.svg](figures/r20p_svhn/triggers_seed3.svg)

**triggers seed4**

![triggers_seed4.svg](figures/r20p_svhn/triggers_seed4.svg)

