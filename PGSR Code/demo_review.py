"""
Supplementary reviewer demo.
This script is intended for lightweight visualization only.
It is not the full training pipeline used for manuscript-level experiments.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 12
plt.rcParams["svg.fonttype"] = "none"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C_PHYSICS = "#D50000"
C_AI = "#0040D0"


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_surface(size=128, roughness=1.0, correlation_length=5.0):
    pad = 32
    large_size = int(size) + 2 * pad
    noise = np.random.randn(large_size, large_size)
    surface = gaussian_filter(noise, sigma=correlation_length)
    surface = surface[pad:-pad, pad:-pad]

    value_range = surface.max() - surface.min()
    if value_range > 0:
        surface = (surface - surface.min()) / value_range

    return surface * roughness


def compute_kappa_map(z_map, resolution=0.15, friction_coef=0.8):
    phi_f = np.arctan(friction_coef)
    dz_dy, dz_dx = np.gradient(z_map, resolution)

    magnitude = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
    n_x = np.clip(-dz_dx / magnitude, -1.0, 1.0)
    psi = np.arccos(n_x)
    alpha = psi - np.pi / 2

    valid_mask = alpha > 0
    critical_angle = np.pi / 2 - phi_f

    kappa = np.zeros_like(z_map)
    locked_mask = (alpha >= critical_angle) & valid_mask
    calc_mask = valid_mask & (~locked_mask)

    kappa[calc_mask] = np.tan(alpha[calc_mask] + phi_f)
    kappa[locked_mask] = 6.0
    return np.clip(kappa, 0, 6.0)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="reflect"),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="reflect"),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AttentionBlock(nn.Module):
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1), nn.BatchNorm2d(inter_ch))
        self.w_x = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.w_g(g) + self.w_x(x)))


class DemoAttentionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(1, 32)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(32, 64))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(64, 128))

        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.att1 = AttentionBlock(64, 64, 32)
        self.dec1 = ConvBlock(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.att2 = AttentionBlock(32, 32, 16)
        self.dec2 = ConvBlock(64, 32)

        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        d1 = self.up1(x3)
        x2 = self.att1(d1, x2)
        d1 = self.dec1(torch.cat([x2, d1], dim=1))

        d2 = self.up2(d1)
        x1 = self.att2(d2, x1)
        d2 = self.dec2(torch.cat([x1, d2], dim=1))

        return self.out(d2)


def train_demo_model(model, epochs=8, batches_per_epoch=8, batch_size=8):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0

        for _ in range(batches_per_epoch):
            surfaces = []
            labels = []

            for _ in range(batch_size):
                roughness = np.random.uniform(0.5, 3.5)
                corr_len = np.random.uniform(3.0, 10.0)

                z = generate_surface(roughness=roughness, correlation_length=corr_len)
                kappa = compute_kappa_map(z)

                surfaces.append(z)
                labels.append(kappa)

            x = torch.tensor(np.array(surfaces), dtype=torch.float32).unsqueeze(1).to(DEVICE)
            y = torch.tensor(np.array(labels), dtype=torch.float32).unsqueeze(1).to(DEVICE)

            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / batches_per_epoch:.4f}")

    model.eval()


def evaluate_sample(model, raw, label):
    x = torch.tensor(raw, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(x).squeeze().cpu().numpy()

    rmse = np.sqrt(np.mean((label - pred) ** 2))
    mae = np.mean(np.abs(label - pred))

    thresh_true = np.percentile(label, 85)
    thresh_pred = np.percentile(pred, 85)
    mask_true = label > thresh_true
    mask_pred = pred > thresh_pred

    inter = np.logical_and(mask_true, mask_pred).sum()
    union = np.logical_or(mask_true, mask_pred).sum()
    iou = inter / union if union > 0 else 0.0

    return pred, rmse, mae, iou, mask_true, mask_pred


def show_demo_figure(model, samples, row_labels, title):
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))

    col_titles = [
        "Topography ($Z$)",
        "Physics ($\\kappa_{true}$)",
        "AI Prediction ($\\kappa_{pred}$)",
        "Overlay"
    ]
    for ax, col_title in zip(axes[0], col_titles):
        ax.set_title(col_title, fontweight="bold", pad=15)

    print(f"\nMetrics for {title}:")
    print(f"{'Condition':<22} | {'RMSE':<8} | {'MAE':<8} | {'IoU':<8}")
    print("-" * 54)

    for i, ((raw, label), row_label) in enumerate(zip(samples, row_labels)):
        pred, rmse, mae, iou, mask_true, mask_pred = evaluate_sample(model, raw, label)

        print(f"{row_label.split('(')[0].strip():<22} | {rmse:.4f}   | {mae:.4f}   | {iou:.4f}")

        axes[i, 0].imshow(raw, cmap="gray")
        axes[i, 0].set_ylabel(row_label, fontsize=11, fontweight="bold")
        axes[i, 0].arrow(10, 10, 30, 0, head_width=5, head_length=5, fc="white", ec="white")
        axes[i, 0].text(10, 25, "Shear", color="white", fontsize=10, fontweight="bold")

        axes[i, 1].imshow(label, cmap="jet", vmin=0, vmax=6)
        axes[i, 2].imshow(pred, cmap="jet", vmin=0, vmax=6)

        axes[i, 3].imshow(raw, cmap="gray", alpha=0.3)
        axes[i, 3].imshow(
            mask_true,
            cmap=LinearSegmentedColormap.from_list("physics_mask", [(0, 0, 0, 0), C_PHYSICS]),
            alpha=0.5
        )
        axes[i, 3].imshow(
            mask_pred,
            cmap=LinearSegmentedColormap.from_list("ai_mask", [(0, 0, 0, 0), C_AI]),
            alpha=0.5
        )
        axes[i, 3].text(
            5, 120, f"IoU: {iou:.2f}",
            color="white",
            fontsize=12,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none")
        )

        for j in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_edgecolor("black")
                spine.set_linewidth(1)

    print("-" * 54)
    fig.suptitle(f"Reviewer Demo: {title}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def show_colorbar():
    fig, ax = plt.subplots(figsize=(6, 0.5))
    norm = plt.Normalize(vmin=0, vmax=6)
    cbar = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap="jet"),
        cax=ax,
        orientation="horizontal"
    )
    cbar.set_label("Frictional Engagement Capacity ($\\kappa$)")
    plt.tight_layout()
    plt.show()


def main():
    set_seed(42)

    print("Initializing supplementary reviewer demo...")
    print(f"Device: {DEVICE}")
    print("This is a lightweight demonstration script for visualization only.")

    model = DemoAttentionUNet().to(DEVICE)
    train_demo_model(model, epochs=8, batches_per_epoch=8, batch_size=8)

    roughness_levels = [1.0, 2.0, 3.5]
    roughness_labels = [
        "Smooth ($\\sigma \\approx 1.0$)",
        "Medium ($\\sigma \\approx 2.0$)",
        "Rough ($\\sigma \\approx 3.5$)"
    ]
    roughness_samples = []
    for r in roughness_levels:
        z = generate_surface(roughness=r, correlation_length=6.0)
        kappa = compute_kappa_map(z)
        roughness_samples.append((z, kappa))

    texture_levels = [3.0, 6.0, 10.0]
    texture_labels = [
        "Dense ($l_c \\approx 3.0$)",
        "Medium ($l_c \\approx 6.0$)",
        "Sparse ($l_c \\approx 10.0$)"
    ]
    texture_samples = []
    for c in texture_levels:
        z = generate_surface(roughness=2.5, correlation_length=c)
        kappa = compute_kappa_map(z)
        texture_samples.append((z, kappa))

    show_demo_figure(model, roughness_samples, roughness_labels, "Roughness Variations")
    show_demo_figure(model, texture_samples, texture_labels, "Texture Variations")
    show_colorbar()

    print("Supplementary reviewer demo completed.")


if __name__ == "__main__":
    main()