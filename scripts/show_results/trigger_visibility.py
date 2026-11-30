"""How visible is a saved generate_labels_trigger_joint trigger?

For each cell, applies its trigger (apply_trigger_raw, exactly as the deploy-time poisoner does) to CIFAR-10
test images and reports, clean vs triggered, in raw [0, 1] space:
  psnr        : mean PSNR in dB (higher = less visible; ~35+ is commonly called imperceptible)
  ssim        : mean SSIM, 11x11 Gaussian window, sigma 1.5 (1 = identical)
  lpips       : mean LPIPS (AlexNet), images scaled to [-1, 1] (0 = identical; <= ~0.02 commonly invisible)
  color_shift : per-channel mean of T(x) - x (R, G, B): the global tint the trigger adds
Run from the repo root on a GPU node:
  python scripts/show_results/trigger_visibility.py --cells hybrid_e4tone_disc2_newexp2,... --out vis.json
A cell is the tag after `threat_model_direct_trigger_joint_`; `--source-only` restricts to the source class.
"""
import argparse
import glob
import json
import sys

import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, ".")
from modules.optimizing_trigger.utils import apply_trigger_raw  # noqa: E402


def gaussian_window(size=11, sigma=1.5, channels=3, device="cpu"):
    g = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    w = (g.t() @ g).expand(channels, 1, size, size).contiguous()
    return w


def ssim(x, y, window, c1=0.01 ** 2, c2=0.03 ** 2):
    ch = x.shape[1]
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=ch)
    mu_y = F.conv2d(y, window, padding=pad, groups=ch)
    sxx = F.conv2d(x * x, window, padding=pad, groups=ch) - mu_x ** 2
    syy = F.conv2d(y * y, window, padding=pad, groups=ch) - mu_y ** 2
    sxy = F.conv2d(x * y, window, padding=pad, groups=ch) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.mean(dim=(1, 2, 3))


def load_trigger(cell, base, model, dataset, seed, device):
    pattern = f"{base}/threat_model_direct_trigger_joint_{cell}/{model}/{dataset}/1vs0/mean/seed{seed}/gen_labels_trigger_joint/trigger/*.pt"
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None, pattern
    t = torch.load(paths[0], map_location=device)
    if not isinstance(t, dict):  # additive-only trigger: a bare delta tensor
        return dict(delta=t.to(device)), paths[0]
    ext = t.get("ext")
    return dict(
        delta=t.get("delta").to(device) if t.get("delta") is not None else None,
        control_grid=t["control_grid"].to(device),
        s=t["warp_s"],
        photo=t["photo"].to(device) if t.get("photo") is not None else None,
        ext={k: v.to(device) for k, v in ext.items()} if ext else None,
    ), paths[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True, help="comma-separated cell tags")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="experiments/federated_experiments")
    ap.add_argument("--model", default="r32p")
    ap.add_argument("--dataset", default="cifar")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-only", type=int, default=None, help="restrict to this source class")
    a = ap.parse_args()

    dev = "cuda"
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    window = gaussian_window(device=dev)
    test = torchvision.datasets.CIFAR10("data/data_cifar10", train=False, transform=torchvision.transforms.ToTensor())
    xs = torch.stack([x for x, y in test if a.source_only is None or y == a.source_only])
    results = []
    for cell in a.cells.split(","):
        trig, path = load_trigger(cell, a.base, a.model, a.dataset, a.seed, dev)
        if trig is None:
            print(f"{cell:55s} trigger missing ({path})")
            results.append(dict(cell=cell, error="trigger missing"))
            continue
        psnr, ss, lpv, shift, n = 0.0, 0.0, 0.0, torch.zeros(3, device=dev), 0
        with torch.no_grad():
            for i in range(0, len(xs), 500):
                x = xs[i:i + 500].to(dev)
                y = apply_trigger_raw(x, trig.get("delta"), trig.get("control_grid"), trig.get("s", 1.0),
                                      trig.get("photo"), trig.get("ext")).clamp(0, 1)
                mse = ((y - x) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
                psnr += (10 * torch.log10(1.0 / mse)).sum().item()
                ss += ssim(x, y, window).sum().item()
                lpv += lp(y * 2 - 1, x * 2 - 1).flatten().sum().item()
                shift += (y - x).mean(dim=(2, 3)).sum(dim=0)
                n += len(x)
        r = dict(cell=cell, trigger=path, n_images=n, psnr=psnr / n, ssim=ss / n, lpips=lpv / n,
                 color_shift_rgb=[round(v, 5) for v in (shift / n).tolist()])
        results.append(r)
        print(f"{cell:55s} PSNR {r['psnr']:5.1f} dB  SSIM {r['ssim']:.3f}  LPIPS {r['lpips']:.4f}  "
              f"shift RGB {r['color_shift_rgb']}")
    json.dump(results, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
