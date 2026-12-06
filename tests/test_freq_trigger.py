"""Unit tests of the frequency-domain chrominance trigger (apply_freq, freq_band_mask, dct_matrix) and of its
place in apply_trigger_raw / HybridPoisoner. Run from the repo root:  python -m unittest tests.test_freq_trigger -v"""
import math
import unittest

import torch

from modules.optimizing_trigger.utils import (
    apply_freq,
    apply_trigger_raw,
    apply_warp,
    dct_matrix,
    freq_band_mask,
)


def rgb_to_ycbcr(x):
    r, g, b = x[..., 0, :, :], x[..., 1, :, :], x[..., 2, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return torch.stack([y, cb, cr], dim=-3)


class FreqTriggerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(4, 3, 32, 32, dtype=torch.float64) * 0.6 + 0.2  # away from the clamp

    def test_dct_orthonormal(self):
        d = dct_matrix(32, dtype=torch.float64)
        self.assertTrue(torch.allclose(d @ d.t(), torch.eye(32, dtype=torch.float64), atol=1e-12))

    def test_zero_is_identity(self):
        self.assertTrue(torch.equal(apply_freq(self.x, torch.zeros(2, 32, 32, dtype=torch.float64)), self.x))

    def test_luma_unchanged_and_chroma_matches_idct(self):
        coef = torch.randn(2, 32, 32, dtype=torch.float64) * 0.01 * freq_band_mask(32, 32, 8, 62)
        out = apply_freq(self.x, coef)
        ycc_in, ycc_out = rgb_to_ycbcr(self.x), rgb_to_ycbcr(out)
        self.assertLess((ycc_out[:, 0] - ycc_in[:, 0]).abs().max().item(), 1e-5)  # luma (BT.601 rounding)
        d = dct_matrix(32, dtype=torch.float64)
        expected = d.t() @ coef @ d
        self.assertLess((ycc_out[:, 1:] - ycc_in[:, 1:] - expected).abs().max().item(), 1e-5)

    def test_parseval(self):
        coef = torch.randn(2, 32, 32, dtype=torch.float64)
        d = dct_matrix(32, dtype=torch.float64)
        self.assertAlmostEqual((d.t() @ coef @ d).norm().item(), coef.norm().item(), places=8)

    def test_band_excludes_dc_no_global_tint(self):
        m = freq_band_mask(32, 32, 0, 62)
        self.assertEqual(m[0, 0].item(), 0.0)  # lo = 0 is raised to 1
        coef = torch.full((2, 32, 32), 0.05, dtype=torch.float64) * freq_band_mask(32, 32, 8, 62)
        change = apply_freq(self.x, coef) - self.x
        self.assertLess(change.mean(dim=(0, 2, 3)).abs().max().item(), 1e-12)  # no mean colour shift
        n = int(freq_band_mask(32, 32, 8, 62).sum())
        self.assertEqual(n, 1024 - 36)  # u + v <= 7: 8 * 9 / 2 = 36 coefficients excluded

    def test_composition_and_clamp(self):
        coef = torch.randn(2, 32, 32, dtype=torch.float64) * 0.02 * freq_band_mask(32, 32, 8, 62)
        delta = torch.randn(3, 32, 32, dtype=torch.float64) * 0.01
        out = apply_trigger_raw(self.x, delta, None, 1.0, None, {"freq": coef})
        self.assertTrue(torch.allclose(out, (apply_freq(self.x, coef) + delta).clamp(0, 1)))
        self.assertGreaterEqual(out.min().item(), 0.0)
        self.assertLessEqual(out.max().item(), 1.0)
        # single image (C, H, W) path
        out1 = apply_trigger_raw(self.x[0], delta, None, 1.0, None, {"freq": coef})
        self.assertTrue(torch.allclose(out1, out[0]))

    def test_warp_zero_budget_is_identity(self):
        cg = torch.randn(1, 2, 8, 8, dtype=torch.float64)
        self.assertTrue(torch.equal(apply_warp(self.x, cg, 0.0), self.x))

    def test_gradient_reaches_coefficients(self):
        coef = torch.zeros(2, 32, 32, requires_grad=True)
        out = apply_trigger_raw(self.x.float(), None, None, 1.0, None, {"freq": coef})
        (out * torch.randn_like(out)).sum().backward()
        self.assertGreater(coef.grad.abs().sum().item(), 0.0)

    def test_hybrid_poisoner_applies_freq(self):
        from PIL import Image
        from torchvision import transforms
        from modules.base_utils.datasets import HybridPoisoner
        coef = torch.randn(2, 32, 32) * 0.03 * freq_band_mask(32, 32, 8, 62)
        trig = {"delta": torch.zeros(3, 32, 32), "control_grid": torch.zeros(1, 2, 8, 8), "warp_k": 8,
                "warp_s": 0.0, "ext": {"freq": coef}}
        img = transforms.ToPILImage()(self.x[0].float())
        out = transforms.ToTensor()(HybridPoisoner(trig).poison(img))
        ref = apply_trigger_raw(transforms.ToTensor()(img), torch.zeros(3, 32, 32), None, 0.0, None, {"freq": coef})
        self.assertLessEqual((out - ref).abs().max().item(), 1.0 / 255 + 1e-6)  # 8-bit quantization only
        self.assertIsInstance(HybridPoisoner(trig).poison(img), Image.Image)

    def test_rms_formula(self):
        m = freq_band_mask(32, 32, 8, 62)
        b = 8 / 255
        coef = b * m * torch.sign(torch.randn(2, 32, 32, dtype=torch.float64))
        d = dct_matrix(32, dtype=torch.float64)
        rms = (d.t() @ coef[0] @ d).pow(2).mean().sqrt().item()
        self.assertAlmostEqual(rms, b * math.sqrt(m.sum().item() / 1024), places=7)


if __name__ == "__main__":
    unittest.main()
