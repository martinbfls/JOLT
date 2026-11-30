import math
import torch
import numpy as np
import scipy.sparse as sp
import osqp
import torch.nn.functional as F
from modules.base_utils.datasets import (
    get_n_classes, load_dataset, MappedDataset, TRANSFORM_TRAIN_XY, TRANSFORM_TEST_XY,
    pick_poisoner,
    CIFAR_TRANSFORM_NORMALIZE_MEAN,   CIFAR_TRANSFORM_NORMALIZE_STD,
    CIFAR_100_TRANSFORM_NORMALIZE_MEAN, CIFAR_100_TRANSFORM_NORMALIZE_STD,
    SVHN_TRANSFORM_NORMALIZE_MEAN,    SVHN_TRANSFORM_NORMALIZE_STD,
    TINY_IMAGENET_TRANSFORM_NORMALIZE_MEAN, TINY_IMAGENET_TRANSFORM_NORMALIZE_STD,
)
from modules.federated_generate_labels.utils import DEFAULT_EXPERT_CONFIG, DEFAULT_ATTACK_ITERATIONS
from modules.base_utils.util import needs_big_ims
from PIL import Image
from torchvision import transforms
from torch.utils.data import Subset, ConcatDataset

RAW_TRANSFORM_X = transforms.ToTensor()
RAW_TRANSFORM_Y = lambda y: y

DATASET_NORMALIZATION = {
    'cifar':         (CIFAR_TRANSFORM_NORMALIZE_MEAN,       CIFAR_TRANSFORM_NORMALIZE_STD),
    'cifar_100':     (CIFAR_100_TRANSFORM_NORMALIZE_MEAN,   CIFAR_100_TRANSFORM_NORMALIZE_STD),
    'svhn':          (SVHN_TRANSFORM_NORMALIZE_MEAN,        SVHN_TRANSFORM_NORMALIZE_STD),
    'tiny_imagenet': (TINY_IMAGENET_TRANSFORM_NORMALIZE_MEAN, TINY_IMAGENET_TRANSFORM_NORMALIZE_STD),
}

def get_norm_tensors(dataset_flag: str, device):
    mean, std = DATASET_NORMALIZATION[dataset_flag]
    mean = torch.tensor(mean, device=device).view(3, 1, 1)
    std  = torch.tensor(std,  device=device).view(3, 1, 1)
    return mean, std


def get_transforms(dataset_flag, train=True, big=False):
    key = dataset_flag + ('_big' if big else '')
    if train:
        return TRANSFORM_TRAIN_XY[key]
    else:
        return TRANSFORM_TEST_XY[key]


def sample_checkpoints(K, S, alpha=0.01, device="cpu"):
    ks = torch.arange(0, K, device=device, dtype=torch.float)
    probs = torch.exp(-alpha * ks)
    probs = probs / probs.sum()
    idx = torch.multinomial(probs, S, replacement=False)
    idx = idx.tolist()
    if K - 1 not in idx:
        idx.append(K - 1)
    idx.sort()
    return idx


def init_delta(mu_shape, strength=6.0, freq=16, horizontal=True, device="cuda", init='stripe'):
    if init == 'stripe':
        C, H, W = mu_shape
        sin_1d = torch.sin(torch.linspace(0, freq * torch.pi, W, device=device))
        mask = sin_1d.view(1, 1, W).expand(C, H, W)
        if horizontal:
            mask = mask.transpose(1, 2)
        delta = strength * mask.clone()
        delta.requires_grad_(True)
    elif init == 'random':
        delta = strength * torch.rand(mu_shape, device=device)
        delta.requires_grad_(True)
    else:
        raise ValueError(f"Unknown init type: {init}")
    return delta


def init_warp_field(k, s, device="cuda"):
    """Control grid (1, 2, k, k) of a WaNet-style warp, in pixels (dx, dy); zero = identity warp. `s` (max
    displacement in pixels) is enforced by apply_warp / the optimizer's post-step clamp, not by the init."""
    return torch.zeros(1, 2, k, k, device=device, requires_grad=True)


def compute_batch_gradients(model, loss_fn, batch, create_graph, retain_graph=False):
    model.zero_grad(set_to_none=True)
    x, y = batch
    logits = model(x)
    loss = loss_fn(logits, y)
    grads = torch.autograd.grad(
        loss,
        model.parameters(),
        create_graph=create_graph,
        retain_graph=retain_graph,
    )
    return grads, logits


def trigger_penalty(delta, mu, eps=1e-8):
    delta_f = delta.view(1, -1)
    mu_f = mu.view(1, -1).detach()
    cos = F.cosine_similarity(delta_f, mu_f).mean()
    return cos + 1.0


def trigger_penalty_hinge(delta, mu_target, mu_source, kappa, eps=1e-8):
    delta_f = delta.view(1, -1)
    diff_f = (mu_target - mu_source).view(1, -1).detach()
    cos = F.cosine_similarity(delta_f, diff_f, eps=eps).mean()
    return F.relu(cos - kappa)


def tv_loss(delta):
    '''Anisotropic total variation of a (C, H, W) trigger perturbation.'''
    dh = (delta[:, 1:, :] - delta[:, :-1, :]).abs().sum()
    dw = (delta[:, :, 1:] - delta[:, :, :-1]).abs().sum()
    return dh + dw

def extract_experts(expert_config, expert_path):
    config = {**DEFAULT_EXPERT_CONFIG, **expert_config}
    expert_starts = []
    for expert in range(config['experts']):
        for epoch in range(config['min'], config['max']):
            for s in config['trajectories']:
                expert_starts.append(expert_path.format(str(expert), str(epoch + 1), str(s)))
    return expert_starts


def get_clean_dataset(dataset_flag, train=True, big=False):
    transform = get_transforms(dataset_flag, train=train, big=big)
    base_dataset = load_dataset(dataset_flag, train=train)
    return MappedDataset(base_dataset, transform)


def get_poison_dataset(dataset_flag, source_label, target_label, delta,
                       train=True, train_pct=1.0, big=False,
                       lambda_target=None, lambda_overflow="clip", seed=0,
                       include_clean=True):
    transform = get_transforms(dataset_flag, train=train, big=big)
    base_dataset = load_dataset(dataset_flag, train=train)

    if train_pct < 1.0:
        n = int(len(base_dataset) * train_pct)
        base_dataset = Subset(base_dataset, np.arange(n))

    labels = np.array([y for _, y in base_dataset])
    poison_inds = np.where(labels == source_label)[0]

    if lambda_target is not None:
        if not (0.0 < lambda_target < 1.0):
            raise ValueError(f"lambda_target must be in (0, 1), got {lambda_target}")
        n_base = len(base_dataset)
        n_s = len(poison_inds)
        n_add = round(lambda_target * n_base / (1 - lambda_target))
        rng = np.random.RandomState(seed)

        if n_add > n_s:
            beta_max = n_s / (n_base + n_s)
            if lambda_overflow == "clip":
                print(
                    f"[get_poison_dataset] lambda_overflow='clip': lambda_target="
                    f"{lambda_target:.6f} needs n_add={n_add} > n_s={n_s} available "
                    f"source-class ({dataset_flag}, source_label={source_label}, "
                    f"train={train}) examples; clipping to n_add={n_s}. Effective "
                    f"lambda={n_s / (n_base + n_s):.6f}, beta_max={beta_max:.6f}."
                )
            elif lambda_overflow == "duplicate":
                poison_inds = rng.choice(poison_inds, size=n_add, replace=True)
            else:
                raise ValueError(
                    f"Unknown lambda_overflow={lambda_overflow!r}, expected "
                    "'clip' or 'duplicate'."
                )
        elif n_add < n_s:
            poison_inds = rng.choice(poison_inds, size=n_add, replace=False)
        # n_add == n_s: use poison_inds as-is.

    poisoner = pick_poisoner('optimized', dataset_flag, target_label, delta)

    poison_subset = Subset(base_dataset, poison_inds)
    poison_dataset = MappedDataset(poison_subset, poisoner)
    poison_dataset = MappedDataset(poison_dataset, transform)

    if not include_clean:
        return poison_dataset

    clean_dataset = MappedDataset(base_dataset, transform)
    return ConcatDataset([clean_dataset, poison_dataset])


def preprocess_for_model(x: torch.Tensor, dataset_flag: str, model_flag: str):
    big = needs_big_ims(model_flag)
    mean, std = get_norm_tensors(dataset_flag, x.device)

    if big:
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        x = F.interpolate(x, size=224, mode='bilinear', align_corners=False)
        if squeeze:
            x = x.squeeze(0)

    if x.dim() == 4:
        mean = mean.unsqueeze(0)
        std  = std.unsqueeze(0)
    x = (x - mean) / std
    return x


def get_raw_clean_dataset(dataset_flag, train=True):
    base_dataset = load_dataset(dataset_flag, train=train)
    def mapper(sample):
        x, y = sample
        return RAW_TRANSFORM_X(x), y  # PIL → tensor [0,1]
    return MappedDataset(base_dataset, mapper)


def get_mu(dataset_flag, y_target, device, model_flag=None):
    dataset = get_raw_clean_dataset(dataset_flag, train=True)
    xs = [x for x, y in dataset if y == y_target]
    if not xs:
        raise ValueError(f"No samples found for class {y_target}")
    mu = torch.stack(xs).to(device).mean(dim=0)
    return mu


def move_to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device)
    elif isinstance(batch, (list, tuple)):
        return type(batch)(move_to_device(b, device) for b in batch)
    return batch


def raw_to_preprocess(x_raw: torch.Tensor, dataset_flag: str, model_flag: str = None):
    if model_flag:
        return preprocess_for_model(x_raw, dataset_flag, model_flag)
    mean, std = get_norm_tensors(dataset_flag, x_raw.device)
    if x_raw.dim() == 4:
        mean = mean.unsqueeze(0)
        std  = std.unsqueeze(0)
    return (x_raw - mean) / std


def raw_to_trigger_preprocess(x_raw: torch.Tensor, delta: torch.Tensor,
                               dataset_flag: str, model_flag: str = None,
                               control_grid: torch.Tensor = None, s: float = 1.0,
                               photo: torch.Tensor = None, ext: dict = None):
    """Preprocessed triggered images. `delta` (additive perturbation) and `control_grid` (warp
    displacement field) are composed by apply_warp/apply_trigger_raw; either may be None, both
    together give the hybrid trigger. `photo` is the optional photometric half (see
    apply_photometric)."""
    x_trig = apply_trigger_raw(x_raw, delta, control_grid, s, photo, ext)
    return raw_to_preprocess(x_trig, dataset_flag, model_flag)


def apply_warp(x_raw: torch.Tensor, control_grid: torch.Tensor, s: float):
    """Image-agnostic warp of x_raw ((C, H, W) or (B, C, H, W), in [0, 1]). The (1, 2, k, k) control grid is a
    displacement field in PIXELS (dx, dy), clamped to [-s, s] here (single source of truth for the budget),
    bicubically upsampled to (H, W), converted to normalized coordinates and added to the identity sampling grid."""
    if s <= 0:  # zero budget: the clamped field is 0, i.e. the identity warp -- skip the resampling
        return x_raw
    squeeze = x_raw.dim() == 3
    if squeeze:
        x_raw = x_raw.unsqueeze(0)
    B, C, H, W = x_raw.shape
    cg = control_grid.clamp(-s, s)
    ups = F.interpolate(cg, size=(H, W), mode="bicubic", align_corners=True)
    ups = ups.permute(0, 2, 3, 1)  # (1, H, W, 2) = (dx_px, dy_px)
    scale = torch.tensor([2 / (W - 1), 2 / (H - 1)], device=x_raw.device, dtype=x_raw.dtype).view(1, 1, 1, 2)
    identity_theta = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=x_raw.device, dtype=x_raw.dtype)
    base = F.affine_grid(identity_theta, (1, C, H, W), align_corners=True)
    grid = (base + ups * scale).clamp(-1, 1)
    warped = F.grid_sample(x_raw, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True,
                           padding_mode="border")
    return warped.squeeze(0) if squeeze else warped


def apply_photometric(x_raw: torch.Tensor, photo: torch.Tensor):
    """Per-channel contrast/brightness of x_raw ((C, H, W) or (B, C, H, W), in [0, 1]). `photo` is a
    (2, C) tensor: row 0 the contrast deviation (gain = 1 + photo[0]), row 1 the brightness shift,
    applied as gain * (x - 0.5) + 0.5 + shift. The result is NOT clamped (apply_trigger_raw does it
    once at the end); photo = 0 is the identity."""
    shape = (-1, 1, 1) if x_raw.dim() == 3 else (1, -1, 1, 1)
    gain = (1.0 + photo[0]).view(shape).to(x_raw.dtype)
    shift = photo[1].view(shape).to(x_raw.dtype)
    return gain * (x_raw - 0.5) + 0.5 + shift


def apply_kernel(x_raw: torch.Tensor, kernel: torch.Tensor):
    """Per-channel 3x3 convolution of x_raw ((C, H, W) or (B, C, H, W)), reflect-padded so the size is
    kept. `kernel` is a (C, 3, 3) DEVIATION from the identity kernel (centre 1, rest 0): kernel = 0
    is the identity, positive off-centre entries blur, negative ones sharpen. The deviation is made
    zero-sum (its per-channel mean is removed) so the kernel always sums to 1: it reshapes the local
    contrast/sharpness but never the mean brightness, which the photometric stages already control."""
    squeeze = x_raw.dim() == 3
    if squeeze:
        x_raw = x_raw.unsqueeze(0)
    C = x_raw.shape[1]
    ident = torch.zeros(3, 3, device=kernel.device, dtype=kernel.dtype)
    ident[1, 1] = 1.0
    kernel = kernel - kernel.mean(dim=(-2, -1), keepdim=True)
    w = (ident + kernel).to(x_raw.dtype).unsqueeze(1)  # (C, 1, 3, 3), depthwise
    out = F.conv2d(F.pad(x_raw, (1, 1, 1, 1), mode="reflect"), w, groups=C)
    return out.squeeze(0) if squeeze else out


def apply_color_mix(x_raw: torch.Tensor, mix: torch.Tensor):
    """Mixes the colour channels of x_raw ((C, H, W) or (B, C, H, W)) at every pixel: out_i =
    sum_j (I + mix)_ij x_j. `mix` is a (C, C) DEVIATION from the identity (0 = identity); it changes
    hue and saturation on top of the per-channel gains of apply_photometric."""
    M = (torch.eye(mix.shape[0], device=mix.device, dtype=mix.dtype) + mix).to(x_raw.dtype)
    if x_raw.dim() == 3:
        return torch.einsum("ij,jhw->ihw", M, x_raw)
    return torch.einsum("ij,bjhw->bihw", M, x_raw)


def apply_photo_local(x_raw: torch.Tensor, photo_local: torch.Tensor):
    """Spatially varying contrast/brightness: `photo_local` is a (2, C, g, g) grid (row 0 the contrast
    deviation, row 1 the brightness shift, per channel), bilinearly upsampled to the image size and
    applied as (1 + a(x, y)) * (x - 0.5) + 0.5 + b(x, y). A constant grid is apply_photometric."""
    H, W = x_raw.shape[-2:]
    up = F.interpolate(photo_local, size=(H, W), mode="bilinear", align_corners=True).to(x_raw.dtype)  # (2, C, H, W)
    gain, shift = 1.0 + up[0], up[1]
    return gain * (x_raw - 0.5) + 0.5 + shift


def apply_tone(x_raw: torch.Tensor, tone: torch.Tensor):
    """Per-channel tone curve: out = x + f_c(x), f_c the piecewise-linear interpolation of the (C, K)
    DEVIATIONS `tone` at K evenly spaced knots of [0, 1] (tone = 0 is the identity). It reshapes the
    intensity response (shadows vs highlights), which a global gain/shift cannot."""
    C, K = tone.shape
    ch = (1, C, 1, 1) if x_raw.dim() == 4 else (C, 1, 1)
    pos = x_raw.clamp(0, 1) * (K - 1)
    dev = torch.zeros_like(x_raw)
    for k in range(K):  # hat basis: weight 1 at knot k, 0 at the neighbouring knots
        dev = dev + tone[:, k].view(ch).to(x_raw.dtype) * torch.relu(1.0 - (pos - k).abs())
    return x_raw + dev


def apply_affine(x_raw: torch.Tensor, aff: torch.Tensor):
    """Global affine transform of x_raw in normalized coordinates ([-1, 1]): `aff` is a (6,) DEVIATION
    (a, b, tx, c, d, ty) from the identity, theta = [[1 + a, b, tx], [c, 1 + d, ty]] (0 = identity):
    small rotation / scale / shear / translation, bilinearly resampled with border padding. One unit of
    any entry moves the image border by 1 half-size (16 px on CIFAR)."""
    squeeze = x_raw.dim() == 3
    if squeeze:
        x_raw = x_raw.unsqueeze(0)
    B = x_raw.shape[0]
    a, b, tx, c, d, ty = aff.unbind()
    theta = torch.stack([torch.stack([1 + a, b, tx]), torch.stack([c, 1 + d, ty])]).to(x_raw.dtype)
    grid = F.affine_grid(theta.unsqueeze(0).expand(B, -1, -1), tuple(x_raw.shape), align_corners=True)
    out = F.grid_sample(x_raw, grid, mode="bilinear", align_corners=True, padding_mode="border")
    return out.squeeze(0) if squeeze else out


def apply_chroma(x_raw: torch.Tensor, chroma: torch.Tensor):
    """Chromatic aberration: a (C, 2, k, k) per-channel displacement field in PIXELS (same convention as
    apply_warp's control grid, bicubically upsampled), each channel resampled with its own field, so the
    colour channels shift relative to one another. 0 = identity. The budget is enforced by the caller."""
    squeeze = x_raw.dim() == 3
    if squeeze:
        x_raw = x_raw.unsqueeze(0)
    out = torch.cat([apply_warp(x_raw[:, c:c + 1], chroma[c].unsqueeze(0), 1e9) for c in range(x_raw.shape[1])], dim=1)
    return out.squeeze(0) if squeeze else out


def apply_vignette(x_raw: torch.Tensor, vig: torch.Tensor):
    """Smooth illumination gain: out = x * (1 + c0*gx + c1*gy + c2*r^2 + c3*r^4) with (gx, gy) in [-1, 1]
    the horizontal/vertical position and r^2 = (gx^2 + gy^2) / 2 in [0, 1]; `vig` is (C, 4), 0 = identity.
    The linear terms are a directional light, the radial ones a vignette."""
    H, W = x_raw.shape[-2:]
    gy = torch.linspace(-1, 1, H, device=x_raw.device, dtype=x_raw.dtype).view(H, 1).expand(H, W)
    gx = torch.linspace(-1, 1, W, device=x_raw.device, dtype=x_raw.dtype).view(1, W).expand(H, W)
    r2 = (gx ** 2 + gy ** 2) / 2
    basis = torch.stack([gx, gy, r2, r2 ** 2])  # (4, H, W)
    gain = 1.0 + torch.einsum("cj,jhw->chw", vig.to(x_raw.dtype), basis)
    return x_raw * gain


def dct_matrix(n: int, device=None, dtype=torch.float32):
    """Orthonormal DCT-II matrix D (n, n): coefficients of a signal v are D @ v, and v = D.T @ coefficients."""
    k = torch.arange(n, device=device, dtype=torch.float64).view(n, 1)
    i = torch.arange(n, device=device, dtype=torch.float64).view(1, n)
    d = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    d[0] /= math.sqrt(2.0)
    return d.to(dtype)


def freq_band_mask(h: int, w: int, lo: int, hi: int, device=None):
    """(h, w) {0, 1} mask of the 2D DCT coefficients (u, v) with lo <= u + v <= hi. lo >= 1 always excludes the
    zero frequency (0, 0), i.e. a global colour shift."""
    u = torch.arange(h, device=device).view(h, 1)
    v = torch.arange(w, device=device).view(1, w)
    s = u + v
    return ((s >= max(lo, 1)) & (s <= hi)).float()


# RGB change produced by a change (dCb, dCr) of the chrominance at constant luma (BT.601 full range, JPEG's
# YCbCr): dR = 1.402 dCr, dG = -0.344136 dCb - 0.714136 dCr, dB = 1.772 dCb. Rows R, G, B; columns Cb, Cr.
_CHROMA_TO_RGB = ((0.0, 1.402), (-0.344136, -0.714136), (1.772, 0.0))


def apply_freq(x_raw: torch.Tensor, freq: torch.Tensor):
    """Frequency-domain chrominance perturbation (FTrojan/FIBA-style "invisible" trigger). `freq` is a (2, H, W)
    tensor of orthonormal 2D DCT coefficients of the change of the Cb and Cr channels (YCbCr, BT.601 full range);
    0 = identity. The inverse DCT gives (dCb, dCr) per pixel, added at constant luma Y -- which, the conversion
    being linear, is exactly RGB -> YCbCr, + (0, dCb, dCr), -> RGB. The band (which coefficients may be non-zero,
    never the zero frequency) and the per-coefficient budget are enforced by the caller (the optimizer's
    projection); orthonormal units: with n coefficients all at +-b, the RMS chroma change is b * sqrt(n / (H W))."""
    if x_raw.shape[-3] != 3:
        raise ValueError(f"apply_freq needs RGB images (3 channels), got {x_raw.shape[-3]}")
    H, W = x_raw.shape[-2:]
    if tuple(freq.shape[-2:]) != (H, W):
        raise ValueError(f"freq coefficients are {tuple(freq.shape[-2:])}, images {(H, W)}")
    dh = dct_matrix(H, device=freq.device, dtype=freq.dtype)
    dw = dh if W == H else dct_matrix(W, device=freq.device, dtype=freq.dtype)
    chroma = dh.t() @ freq @ dw  # (2, H, W): dCb, dCr in [0, 1] units
    m = torch.tensor(_CHROMA_TO_RGB, device=freq.device, dtype=freq.dtype)  # (3, 2)
    d_rgb = torch.einsum("cj,jhw->chw", m, chroma).to(x_raw.dtype)
    return x_raw + (d_rgb if x_raw.dim() == 3 else d_rgb.unsqueeze(0))


def apply_trigger_raw(x_raw: torch.Tensor, delta: torch.Tensor = None,
                      control_grid: torch.Tensor = None, s: float = 1.0,
                      photo: torch.Tensor = None, ext: dict = None):
    """The composed trigger in RAW [0, 1] space -- single source of truth for the composition
    order, shared by the optimizer (generate_labels_trigger_joint), the LPIPS penalty and the
    deploy-time poisoners (modules/base_utils/datasets.py):

        clamp(apply_photometric(apply_warp(x_raw, control_grid, s), photo) + delta, 0, 1)

    `ext` (optional, hybrid only) holds the extra expressive transformations, each a deviation from the
    identity: {"kernel": (C, 3, 3), "color_mix": (C, C), "photo_local": (2, C, g, g), "affine": (6,),
    "chroma": (C, 2, k, k), "tone": (C, K), "vignette": (C, 4), "freq": (2, H, W)}. They slot in as
    warp -> affine -> chroma -> kernel -> color_mix -> tone -> photo -> photo_local -> vignette -> freq
    -> + delta; a missing key skips that stage. `s` <= 0 makes the warp the identity (skipped).

    `photo` (optional, trigger_type='hybrid' only) is the per-channel contrast/brightness half. None
    skips it; all-zeros neutralizes it (identity up to ~3e-8 float rounding), reproducing the warp +
    additive trigger. Either component may be None: `control_grid=None` gives the pure additive trigger
    (trigger_type='additive'), `delta=None` the pure warp ('warp', apply_warp alone -- it needs
    no clamp, grid_sample interpolating an in-range image stays in range), both the hybrid one
    ('hybrid'). The warp comes FIRST so the additive pattern lands unaltered on top of the warped
    image: ||.||_inf of the additive component in the final image is then exactly ||delta||_inf,
    and each component zeroed out reduces the hybrid trigger exactly to the other one."""
    ext = ext or {}
    x_trig = x_raw if control_grid is None else apply_warp(x_raw, control_grid, s)
    if "affine" in ext:
        x_trig = apply_affine(x_trig, ext["affine"])
    if "chroma" in ext:
        x_trig = apply_chroma(x_trig, ext["chroma"])
    if "kernel" in ext:
        x_trig = apply_kernel(x_trig, ext["kernel"])
    if "color_mix" in ext:
        x_trig = apply_color_mix(x_trig, ext["color_mix"])
    if "tone" in ext:
        x_trig = apply_tone(x_trig, ext["tone"])
    if photo is not None:
        x_trig = apply_photometric(x_trig, photo)
    if "photo_local" in ext:
        x_trig = apply_photo_local(x_trig, ext["photo_local"])
    if "vignette" in ext:
        x_trig = apply_vignette(x_trig, ext["vignette"])
    if "freq" in ext:
        x_trig = apply_freq(x_trig, ext["freq"])
    if delta is not None:
        x_trig = x_trig + (delta if x_trig.dim() == 3 else delta.unsqueeze(0))
    if delta is not None or photo is not None or ext:
        x_trig = x_trig.clamp(0, 1)
    return x_trig


def raw_to_warp_preprocess(x_raw: torch.Tensor, control_grid: torch.Tensor,
                           dataset_flag: str, model_flag: str = None, s: float = 1.0):
    return raw_to_trigger_preprocess(x_raw, None, dataset_flag, model_flag,
                                     control_grid=control_grid, s=s)
