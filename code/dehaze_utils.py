"""Shared helpers: network loading, PSNR / SSIM, loss, evaluation loop, plotting."""
import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NET_FILENAMES = ("Dehazing Network.py", "dehazing_network.py", "Dehazing_Network.py")


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def find_network_file(net_file=None, data_root=None) -> Path:
    """Locate the provided network definition ('Dehazing Network.py').

    The file name contains a space, so it cannot be imported with a normal
    ``import`` statement; it is loaded by path instead (see ``build_model``).
    """
    if net_file:
        path = Path(net_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Network file not found: {path}")
        return path
    folders = ([Path(data_root).expanduser()] if data_root else []) + [Path(__file__).resolve().parent, Path.cwd()]
    for folder in folders:
        for name in NET_FILENAMES:
            if (folder / name).is_file():
                return folder / name
    raise FileNotFoundError("Could not find 'Dehazing Network.py'. Pass --net_file /path/to/'Dehazing Network.py' "
                            "or put it in --data_root or next to this script.")


def build_model(net_file, gps: int = 3, dim: int = 64) -> nn.Module:
    """Import ``dehaze_net`` from the given file and instantiate it (the file itself is not modified)."""
    spec = importlib.util.spec_from_file_location("dehaze_network_module", str(net_file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dehaze_net(gps=gps, dim=dim)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def psnr(pred: torch.Tensor, gt: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Per-image PSNR in dB for (N, C, H, W) tensors."""
    mse = ((pred - gt) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10.0 * torch.log10(data_range ** 2 / mse)


_WINDOW_CACHE = {}


def _gaussian_window(channels, size, sigma, device, dtype):
    key = (channels, size, sigma, device, dtype)
    if key not in _WINDOW_CACHE:
        coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        _WINDOW_CACHE[key] = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    return _WINDOW_CACHE[key]


def ssim(pred: torch.Tensor, gt: torch.Tensor, data_range: float = 1.0,
         window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-image SSIM (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5, K1=0.01, K2=0.03).

    Differentiable, so it is used both as the evaluation metric and as an optional loss term.
    The SSIM map is averaged over the valid region (no border padding) and over channels.
    """
    h, w = pred.shape[-2:]
    if min(h, w) < window_size:
        raise ValueError(f"Image ({h}x{w}) is smaller than the SSIM window ({window_size}).")
    c = pred.shape[1]
    win = _gaussian_window(c, window_size, sigma, pred.device, pred.dtype)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    mu_x = F.conv2d(pred, win, groups=c)
    mu_y = F.conv2d(gt, win, groups=c)
    sxx = F.conv2d(pred * pred, win, groups=c) - mu_x ** 2
    syy = F.conv2d(gt * gt, win, groups=c) - mu_y ** 2
    sxy = F.conv2d(pred * gt, win, groups=c) - mu_x * mu_y

    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return ssim_map.flatten(1).mean(1)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
class DehazeLoss(nn.Module):
    """L1 reconstruction loss, optionally plus ``ssim_weight * (1 - SSIM)``.

    ``ssim_weight = 0`` (default) is the plain L1 baseline.
    """

    def __init__(self, ssim_weight: float = 0.0):
        super().__init__()
        self.ssim_weight = ssim_weight

    def forward(self, pred, gt):
        loss = F.l1_loss(pred, gt)
        if self.ssim_weight > 0:
            loss = loss + self.ssim_weight * (1.0 - ssim(pred, gt).mean())
        return loss


# --------------------------------------------------------------------------- #
# Evaluation loop (validation)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    """Mean loss / PSNR / SSIM over a loader yielding (hazy, gt, id). Outputs are clamped to [0, 1]."""
    model.eval()
    n, loss_sum, psnr_sum, ssim_sum = 0, 0.0, 0.0, 0.0
    for hazy, gt, *_ in loader:
        hazy, gt = hazy.to(device), gt.to(device)
        pred = model(hazy)
        if criterion is not None:
            loss_sum += criterion(pred, gt).item() * hazy.size(0)
        pred = pred.clamp(0, 1)
        psnr_sum += psnr(pred, gt).sum().item()
        ssim_sum += ssim(pred, gt).sum().item()
        n += hazy.size(0)
    return {"loss": loss_sum / n, "psnr": psnr_sum / n, "ssim": ssim_sum / n}


# --------------------------------------------------------------------------- #
# Images / plotting
# --------------------------------------------------------------------------- #
def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """3xHxW float in [0, 1] -> HxWx3 uint8."""
    return (t.detach().clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy()


def plot_history(history, path) -> None:
    """Training / validation loss, validation PSNR and SSIM curves -> one PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(key):
        pts = [(h["epoch"], h[key]) for h in history if h.get(key) is not None]
        return [p[0] for p in pts], [p[1] for p in pts]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ex, ey = series("train_loss")
    axes[0].plot(ex, ey, label="train")
    vx, vy = series("val_loss")
    if vx:
        axes[0].plot(vx, vy, label="validation", marker="o", ms=3)
    axes[0].set(title="Loss", xlabel="epoch", ylabel="loss")
    axes[0].legend()
    for ax, key, title, unit in ((axes[1], "val_psnr", "Validation PSNR", "dB"),
                                 (axes[2], "val_ssim", "Validation SSIM", "")):
        x, y = series(key)
        if x:
            ax.plot(x, y, marker="o", ms=3, color="tab:green")
        ax.set(title=title, xlabel="epoch", ylabel=unit or "SSIM")
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
