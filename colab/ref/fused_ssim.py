"""PyTorch stand-in for rahul-goel/fused-ssim (CUDA build fails on torch 2.14 headers without C++20)."""
import torch
import torch.nn.functional as F

_W = {}


def _win(c, device, dtype):
    key = (c, device, dtype)
    if key not in _W:
        g = torch.exp(-((torch.arange(11, dtype=torch.float32) - 5) ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        _W[key] = (g[:, None] @ g[None, :])[None, None].repeat(c, 1, 1, 1).to(device=device, dtype=dtype)
    return _W[key]


def fused_ssim(img1, img2, padding="same", train=True):
    c = img1.shape[1]
    w = _win(c, img1.device, img1.dtype)
    pad = 5 if padding == "same" else 0
    mu1 = F.conv2d(img1, w, padding=pad, groups=c)
    mu2 = F.conv2d(img2, w, padding=pad, groups=c)
    s11 = F.conv2d(img1 * img1, w, padding=pad, groups=c) - mu1 ** 2
    s22 = F.conv2d(img2 * img2, w, padding=pad, groups=c) - mu2 ** 2
    s12 = F.conv2d(img1 * img2, w, padding=pad, groups=c) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))).mean()
