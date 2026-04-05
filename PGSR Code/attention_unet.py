"""
attention_unet.py

Compact Attention U-Net definition for reviewer inspection.

This module contains the network architecture used to predict the
physics field from surface topography in a lightweight and readable form.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Two-layer convolutional block with BatchNorm and ReLU.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class AttentionGate(nn.Module):
    """
    Attention gate for filtering encoder features using decoder context.
    """

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.gate_proj = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1),
            nn.BatchNorm2d(inter_channels),
        )
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1),
            nn.BatchNorm2d(inter_channels),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        weights = self.attention(self.relu(self.gate_proj(gate) + self.skip_proj(skip)))
        return skip * weights


class AttentionUNet(nn.Module):
    """
    Lightweight 3-stage Attention U-Net for dense physics-field prediction.

    Input
    -----
    Tensor of shape (B, 1, H, W)

    Output
    ------
    Tensor of shape (B, 1, H, W)
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        super().__init__()

        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            ConvBlock(32, 64),
        )
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            ConvBlock(64, 128),
        )

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att1 = AttentionGate(gate_channels=64, skip_channels=64, inter_channels=32)
        self.dec1 = ConvBlock(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.att2 = AttentionGate(gate_channels=32, skip_channels=32, inter_channels=16)
        self.dec2 = ConvBlock(64, 32)

        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        u1 = self.up1(x3)
        x2_att = self.att1(u1, x2)
        u1 = torch.cat([u1, x2_att], dim=1)
        u1 = self.dec1(u1)

        u2 = self.up2(u1)
        x1_att = self.att2(u2, x1)
        u2 = torch.cat([u2, x1_att], dim=1)
        u2 = self.dec2(u2)

        return self.out_conv(u2)


__all__ = [
    "ConvBlock",
    "AttentionGate",
    "AttentionUNet",
]