"""
data_engine.py

Lightweight physics-based data engine for reviewer inspection.

This module provides:
1. Synthetic rough-surface generation on GPU
2. Physics-based computation of the kappa ground-truth field

It is intended as a compact demonstration of the data generation
mechanism used in the study, rather than the full experimental pipeline.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_kappa_torch(
    z_tensor: torch.Tensor,
    pixel_size: float = 2e-6,
    friction_angle_deg: float = 30.0,
    kappa_max: float = 6.0,
) -> torch.Tensor:
    """
    Compute the physics-based kappa field from a surface height map.

    Parameters
    ----------
    z_tensor : torch.Tensor
        Surface height map tensor of shape (B, 1, H, W).
    pixel_size : float, optional
        Physical pixel size used in the finite-difference gradient calculation.
    friction_angle_deg : float, optional
        Friction angle in degrees. The friction coefficient is defined as tan(angle).
    kappa_max : float, optional
        Upper clipping bound for the kappa field.

    Returns
    -------
    torch.Tensor
        Kappa ground-truth tensor of shape (B, 1, H, W).
    """
    mu = torch.tensor(
        np.tan(np.deg2rad(friction_angle_deg)),
        dtype=z_tensor.dtype,
        device=z_tensor.device,
    )

    kernel_x = (
        torch.tensor([[-1.0, 0.0, 1.0]], dtype=z_tensor.dtype, device=z_tensor.device)
        .view(1, 1, 1, 3)
        / (2.0 * pixel_size)
    )
    kernel_y = (
        torch.tensor([[-1.0], [0.0], [1.0]], dtype=z_tensor.dtype, device=z_tensor.device)
        .view(1, 1, 3, 1)
        / (2.0 * pixel_size)
    )

    z_pad_x = F.pad(z_tensor, (1, 1, 0, 0), mode="reflect")
    dx = F.conv2d(z_pad_x, kernel_x)

    z_pad_y = F.pad(z_tensor, (0, 0, 1, 1), mode="reflect")
    _dy = F.conv2d(z_pad_y, kernel_y)

    directional_slope = torch.relu(dx)
    tan_alpha = directional_slope

    kappa = (tan_alpha + mu) / (1.0 - tan_alpha * mu + 1e-8)
    alpha = torch.atan(directional_slope)
    alpha_critical = torch.tensor(np.pi / 2.0, dtype=z_tensor.dtype, device=z_tensor.device) - torch.atan(mu)

    kappa = torch.clamp(kappa, 0.0, kappa_max)
    locked_mask = alpha >= alpha_critical
    kappa[locked_mask] = kappa_max

    return kappa


def generate_simulated_batch(
    batch_size: int,
    image_size: int = 128,
    sigma_range: tuple[float, float] = (0.5, 3.0),
    amplitude_range: tuple[float, float] = (0.5e-5, 3.5e-5),
    kernel_size: int = 21,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a batch of synthetic rough surfaces and their kappa labels.

    Parameters
    ----------
    batch_size : int
        Number of samples in the batch.
    image_size : int, optional
        Spatial resolution of the generated surface maps.
    sigma_range : tuple[float, float], optional
        Range of Gaussian smoothing sigma values used to control texture scale.
    amplitude_range : tuple[float, float], optional
        Range of surface amplitude scaling factors.
    kernel_size : int, optional
        Size of the Gaussian kernel used for smoothing.

    Returns
    -------
    z_norm : torch.Tensor
        Normalized surface maps of shape (B, 1, H, W).
    kappa_gt : torch.Tensor
        Physics-based kappa labels of shape (B, 1, H, W).
    params : torch.Tensor
        Per-sample parameter tensor of shape (B, 2),
        where columns correspond to:
        [scaled_amplitude, smoothing_sigma].
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer.")

    noise = torch.randn(batch_size, 1, image_size, image_size, device=DEVICE)

    sigma = np.random.uniform(*sigma_range)
    half_width = kernel_size // 2
    x = torch.arange(-half_width, half_width + 1, dtype=torch.float32, device=DEVICE)

    kernel_1d = torch.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel_2d = kernel_1d[:, None] @ kernel_1d[None, :]
    kernel_2d = kernel_2d / kernel_2d.sum()
    kernel = kernel_2d.view(1, 1, kernel_size, kernel_size)

    z = F.conv2d(noise, kernel, padding=half_width)

    z_min = z.flatten(2).min(dim=2)[0].view(-1, 1, 1, 1)
    z_max = z.flatten(2).max(dim=2)[0].view(-1, 1, 1, 1)
    z_norm = (z - z_min) / (z_max - z_min + 1e-8)

    amp_low, amp_high = amplitude_range
    amplitude = torch.rand(batch_size, 1, 1, 1, device=DEVICE) * (amp_high - amp_low) + amp_low
    z_physical = z_norm * amplitude

    kappa_gt = calculate_kappa_torch(z_physical)

    params = torch.stack(
        [
            amplitude.flatten() * 1e5,
            torch.full((batch_size,), float(sigma), device=DEVICE),
        ],
        dim=1,
    )

    return z_norm, kappa_gt, params


__all__ = [
    "DEVICE",
    "calculate_kappa_torch",
    "generate_simulated_batch",
]