"""Clean / triggered / |difference| x AMP grid of N source-class CIFAR-10 test images for several cells, upscaled
(nearest) so the trigger can be judged by eye; plus, per cell, how much of the change the frequency (Cb/Cr DCT) stage
makes and how much of it survives the deploy-time 8-bit rounding (the poisoners go through PIL).
  python scripts/show_results/trigger_preview_grid.py --cells a,b,c --out grid.png [--n 8 --scale 4 --amp 5]"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402

sys.path.insert(0, ".")
from modules.optimizing_trigger.utils import apply_trigger_raw  # noqa: E402
from scripts.show_results.trigger_visibility import load_trigger  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="experiments/federated_experiments")
    ap.add_argument("--source", type=int, default=9)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--amp", type=float, default=5.0)
    a = ap.parse_args()
    test = torchvision.datasets.CIFAR10("data/data_cifar10", train=False, transform=torchvision.transforms.ToTensor())
    xs = torch.stack([x for x, y in test if y == a.source][: a.n])
    cells = a.cells.split(",")
    up = lambda t: F.interpolate(t, scale_factor=a.scale, mode="nearest")  # noqa: E731
    fig, axes = plt.subplots(3 * len(cells), 1, figsize=(a.n * a.scale * 0.45, 3 * len(cells) * a.scale * 0.5))
    for ci, cell in enumerate(cells):
        trig, _ = load_trigger(cell, a.base, "r32p", "cifar", 0, "cpu")
        args = (trig.get("delta"), trig.get("control_grid"), trig.get("s", 1.0), trig.get("photo"))
        with torch.no_grad():
            y = apply_trigger_raw(xs, *args, trig.get("ext")).clamp(0, 1)
            yq = (y * 255).round() / 255  # what the deploy-time poisoner hands to the model
            ext = dict(trig.get("ext") or {})
            if "freq" in ext:
                ext_nf = {k: v for k, v in ext.items() if k != "freq"}
                y_nf = apply_trigger_raw(xs, *args, ext_nf or None).clamp(0, 1)
                f = y - y_nf
                fq = yq - (y_nf * 255).round() / 255
                rms = lambda t: t.pow(2).mean().sqrt().item()  # noqa: E731
                print(f"{cell}: RMS change total {rms(y - xs):.4f}, freq stage {rms(f):.4f}, freq share of energy "
                      f"{rms(f) ** 2 / max(rms(y - xs) ** 2, 1e-12):.2f}; after 8-bit rounding the freq stage "
                      f"correlates {F.cosine_similarity(f.flatten(), fq.flatten(), dim=0).item():.3f} with itself")
            else:
                print(f"{cell}: RMS change total {(y - xs).pow(2).mean().sqrt().item():.4f} (no freq stage)")
        rows = [("clean", xs), ("triggered", yq), (f"|diff| x{a.amp:g}", ((yq - xs).abs() * a.amp).clamp(0, 1))]
        for ri, (name, t) in enumerate(rows):
            ax = axes[3 * ci + ri]
            ax.imshow(torchvision.utils.make_grid(up(t), nrow=a.n, padding=2, pad_value=1).permute(1, 2, 0).numpy())
            ax.set_title(f"{cell} -- {name}", fontsize=9, loc="left")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("written", a.out)


if __name__ == "__main__":
    main()
