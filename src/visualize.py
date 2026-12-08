"""Xuất các biểu đồ so sánh trực quan chất lượng cao (PNG 200 DPI) dùng trực tiếp cho báo cáo Đề 23."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .datasets import TestImage

# Cấu hình font hỗ trợ đầy đủ tiếng Việt
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 10
plt.rcParams["axes.labelsize"] = 9
plt.rcParams["xtick.labelsize"] = 8
plt.rcParams["ytick.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 8


def plot_dataset_overview(dataset: Sequence[TestImage], out_path: Path) -> None:
    """Vẽ tổng quan bộ dữ liệu ảnh kiểm thử và Ground Truth (nếu có)."""
    n = len(dataset)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.2), dpi=200)
    if n == 1:
        axes = axes.reshape(2, 1)

    for idx, item in enumerate(dataset):
        axes[0, idx].imshow(item.image, cmap="gray", vmin=0, vmax=255)
        axes[0, idx].set_title(item.title, fontsize=9, fontweight="bold")
        axes[0, idx].axis("off")

        if item.ground_truth is not None:
            axes[1, idx].imshow(item.ground_truth, cmap="gray", vmin=0, vmax=1)
            axes[1, idx].set_title(f"Ground Truth ({int(item.ground_truth.sum())} px)", fontsize=8.5)
        else:
            axes[1, idx].text(
                0.5,
                0.5,
                "Ảnh cảnh thực tế\n(Đánh giá trực quan)",
                ha="center",
                va="center",
                fontsize=9,
                color="#444444",
            )
            axes[1, idx].set_facecolor("#f2f2f2")
        axes[1, idx].set_xticks([])
        axes[1, idx].set_yticks([])

    fig.suptitle("Bộ dữ liệu thực nghiệm Đề 23: Ảnh tổng hợp (có Ground Truth) & Ảnh cảnh mô phỏng", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_clean_comparison_grid(
    title: str,
    image: np.ndarray,
    ground_truth: np.ndarray | None,
    spatial_results: List[Tuple[str, np.ndarray, str]],
    fourier_results: List[Tuple[str, np.ndarray, str]],
    out_path: Path,
) -> None:
    """Vẽ lưới so sánh 2 hàng: Hàng 1 = Ảnh gốc + Miền không gian; Hàng 2 = GT (hoặc góc nhìn) + Miền Fourier."""
    cols = max(len(spatial_results), len(fourier_results)) + 1
    fig, axes = plt.subplots(2, cols, figsize=(2.75 * cols, 6.7), dpi=200)

    # Cột 0: Ảnh gốc và Ground Truth
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Ảnh gốc", fontweight="bold", color="#1a365d")
    axes[0, 0].axis("off")

    if ground_truth is not None:
        axes[1, 0].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
        axes[1, 0].set_title("Biên chuẩn (Ground Truth)", fontweight="bold", color="#1a365d")
        axes[1, 0].axis("off")
    else:
        axes[1, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[1, 0].set_title("Ảnh gốc (tham chiếu)", fontweight="bold", color="#1a365d")
        axes[1, 0].axis("off")

    # Hàng 0: Miền Không gian
    for i in range(1, cols):
        ax = axes[0, i]
        if i - 1 < len(spatial_results):
            name, edge_map, subtitle = spatial_results[i - 1]
            ax.imshow(edge_map, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"[Không gian] {name}\n{subtitle}", fontsize=8.2, color="#0b5394")
        ax.axis("off")

    # Hàng 1: Miền Fourier
    for i in range(1, cols):
        ax = axes[1, i]
        if i - 1 < len(fourier_results):
            name, edge_map, subtitle = fourier_results[i - 1]
            ax.imshow(edge_map, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"[Fourier] {name}\n{subtitle}", fontsize=8.2, color="#990000")
        ax.axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.02, hspace=0.30, wspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fourier_ringing_analysis(
    image: np.ndarray,
    ihpf_res: Dict[str, Any],
    bhpf_res: Dict[str, Any],
    ghpf_res: Dict[str, Any],
    profile_row: int,
    out_path: Path,
) -> None:
    """Minh hoạ phổ tần số 2D, hàm truyền H(u,v), ảnh biên độ HPF và lát cắt 1D chứng minh hiệu ứng Ringing."""
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.6), dpi=200)

    # Hàng 0: Ảnh gốc & 3 hàm truyền H(u,v)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].axhline(profile_row, color="red", linestyle="--", linewidth=1.2)
    axes[0, 0].set_title(f"Ảnh gốc (vạch đỏ: dòng y={profile_row})", fontweight="bold")
    axes[0, 0].axis("off")

    for col, (label, res) in enumerate(
        [("Ideal HPF (IHPF)", ihpf_res), ("Butterworth HPF (n=2)", bhpf_res), ("Gaussian HPF (GHPF)", ghpf_res)],
        start=1,
    ):
        axes[0, col].imshow(res["filter_mask"], cmap="inferno", vmin=0, vmax=1)
        axes[0, col].set_title(f"Mặt nạ {label}\n(D0={res['d0']})", fontweight="bold")
        axes[0, col].axis("off")

    # Hàng 1: Phổ gốc và 3 phổ sau lọc
    axes[1, 0].imshow(ihpf_res["spectrum_orig_log"], cmap="magma")
    axes[1, 0].set_title("Phổ gốc log(1+|F(u,v)|)")
    axes[1, 0].axis("off")

    for col, (label, res) in enumerate(
        [("Phổ sau IHPF", ihpf_res), ("Phổ sau BHPF", bhpf_res), ("Phổ sau GHPF", ghpf_res)],
        start=1,
    ):
        axes[1, col].imshow(res["spectrum_filt_log"], cmap="magma")
        axes[1, col].set_title(label)
        axes[1, col].axis("off")

    # Hàng 2: Lát cắt 1D so sánh Ringing + 3 bản đồ đáp ứng |response|
    x = np.arange(image.shape[1])
    axes[2, 0].plot(x, ihpf_res["response"][profile_row], label="IHPF (Ringing mạnh)", color="#d62728", linewidth=1.1)
    axes[2, 0].plot(x, bhpf_res["response"][profile_row], label="BHPF (n=2, nhẹ)", color="#ff7f0e", linewidth=1.1)
    axes[2, 0].plot(x, ghpf_res["response"][profile_row], label="GHPF (Mượt, không ringing)", color="#1f77b4", linewidth=1.2)
    axes[2, 0].axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    axes[2, 0].set_title(f"Lát cắt đáp ứng 1D tại y={profile_row}", fontweight="bold")
    axes[2, 0].set_xlabel("Toạ độ x (pixel)")
    axes[2, 0].set_ylabel("Biên độ đáp ứng HPF")
    axes[2, 0].legend(loc="upper right", fontsize=7.2)
    axes[2, 0].grid(True, alpha=0.3)

    for col, (label, res) in enumerate(
        [("Đáp ứng |IHPF| (Gợn sóng rõ)", ihpf_res), ("Đáp ứng |BHPF|", bhpf_res), ("Đáp ứng |GHPF| (Sạch)", ghpf_res)],
        start=1,
    ):
        mag = res["magnitude"]
        vmax = float(np.percentile(mag, 99.0)) + 1e-6
        axes[2, col].imshow(mag, cmap="gray", vmin=0, vmax=vmax)
        axes[2, col].set_title(label)
        axes[2, col].axis("off")

    fig.suptitle("Phân tích phổ Fourier và hiện tượng gợn sóng (Ringing / Gibbs Phenomenon)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_parameter_sensitivity(
    d0_panels: List[Tuple[str, np.ndarray, str]],
    order_panels: List[Tuple[str, np.ndarray, str]],
    out_path: Path,
) -> None:
    """Vẽ ảnh hưởng của tần số cắt D0 (GHPF) và bậc lọc n (BHPF)."""
    cols = max(len(d0_panels), len(order_panels))
    fig, axes = plt.subplots(2, cols, figsize=(3.1 * cols, 6.2), dpi=200)

    for idx, (label, edges, sub) in enumerate(d0_panels):
        axes[0, idx].imshow(edges, cmap="gray", vmin=0, vmax=1)
        axes[0, idx].set_title(f"{label}\n{sub}", fontsize=8.8)
        axes[0, idx].axis("off")

    for idx, (label, edges, sub) in enumerate(order_panels):
        axes[1, idx].imshow(edges, cmap="gray", vmin=0, vmax=1)
        axes[1, idx].set_title(f"{label}\n{sub}", fontsize=8.8)
        axes[1, idx].axis("off")

    fig.suptitle("Khảo sát độ nhạy tham số miền Fourier: Tần số cắt D0 (hàng trên) & Bậc Butterworth n (hàng dưới)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_noise_visual_comparison(
    noisy_img: np.ndarray,
    sigma: float,
    psnr_val: float,
    panels: List[Tuple[str, np.ndarray, str]],
    out_path: Path,
) -> None:
    """So sánh trực quan khả năng phát hiện biên trên ảnh bị nhiễu Gaussian."""
    total = len(panels) + 1
    cols = 4
    rows = int(np.ceil(total / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows), dpi=200)
    axes_flat = axes.ravel()

    axes_flat[0].imshow(noisy_img, cmap="gray", vmin=0, vmax=255)
    axes_flat[0].set_title(f"Ảnh nhiễu Gaussian\n(σ={sigma}, PSNR={psnr_val:.1f} dB)", fontweight="bold")
    axes_flat[0].axis("off")

    for idx, (name, edge_map, sub) in enumerate(panels, start=1):
        axes_flat[idx].imshow(edge_map, cmap="gray", vmin=0, vmax=1)
        axes_flat[idx].set_title(f"{name}\n{sub}", fontsize=8.5)
        axes_flat[idx].axis("off")

    for idx in range(total, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(f"So sánh độ bền dưới nhiễu Gaussian (σ = {sigma})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_noise_robustness_curves(
    sigmas: List[float],
    f1_by_method: Dict[str, List[float]],
    pfom_by_method: Dict[str, List[float]],
    out_path: Path,
) -> None:
    """Vẽ đường cong suy giảm F1-Score (tol=1px) và PFOM theo cường độ nhiễu Gaussian."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    styles = {
        "Spatial Sobel": ("#1f77b4", "--", "o"),
        "Spatial LoG": ("#2ca02c", "-", "s"),
        "Spatial Canny": ("#0b5394", "-", "^"),
        "Fourier IHPF": ("#d62728", ":", "x"),
        "Fourier GHPF": ("#ff7f0e", "--", "d"),
        "Fourier Band-Pass": ("#9467bd", "-.", "v"),
        "Fourier LoG": ("#8c564b", "-", "P"),
    }

    for name in f1_by_method:
        color, ls, marker = styles.get(name, ("black", "-", "o"))
        ax1.plot(sigmas, f1_by_method[name], label=name, color=color, linestyle=ls, marker=marker, linewidth=1.8, markersize=5.5)
        ax2.plot(sigmas, pfom_by_method[name], label=name, color=color, linestyle=ls, marker=marker, linewidth=1.8, markersize=5.5)

    ax1.set_title("F1-Score (dung sai 1 px) theo mức nhiễu Gaussian", fontweight="bold")
    ax1.set_xlabel("Độ lệch chuẩn nhiễu σ")
    ax1.set_ylabel("F1-Score")
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7.8)

    ax2.set_title("Pratt's Figure of Merit (PFOM) theo mức nhiễu Gaussian", fontweight="bold")
    ax2.set_xlabel("Độ lệch chuẩn nhiễu σ")
    ax2.set_ylabel("PFOM")
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=7.8)

    fig.suptitle("Đánh giá định lượng độ bền kháng nhiễu: Miền Không gian vs Miền Fourier", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_periodic_noise_showcase(
    noisy_img: np.ndarray,
    sobel_edges: np.ndarray,
    sobel_sub: str,
    canny_edges: np.ndarray,
    canny_sub: str,
    notch_res: Dict[str, Any],
    notch_sub: str,
    out_path: Path,
) -> None:
    """Minh hoạ lợi thế vượt trội của miền Fourier trên ảnh bị nhiễu tuần hoàn (Sinusoidal Noise)."""
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), dpi=200)

    axes[0, 0].imshow(noisy_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Ảnh bị nhiễu tuần hoàn (Sinusoidal)", fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(notch_res["spectrum_orig_log"], cmap="magma")
    for pu, pv in notch_res["detected_peaks"]:
        p, q = notch_res["spectrum_orig_log"].shape
        axes[0, 1].plot(pv, pu, "o", markersize=8, fillstyle="none", color="cyan", markeredgewidth=1.4)
        axes[0, 1].plot(q - pv, p - pu, "o", markersize=8, fillstyle="none", color="cyan", markeredgewidth=1.4)
    axes[0, 1].set_title(f"Phổ gốc & Tự phát hiện {len(notch_res['detected_peaks'])} cặp đỉnh nhiễu", fontweight="bold")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(notch_res["spectrum_denoised_log"], cmap="magma")
    axes[0, 2].set_title("Phổ sau lọc chặn dải (Notch Reject)", fontweight="bold")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(sobel_edges, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"[Không gian] Sobel\n{sobel_sub}", color="#0b5394")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(canny_edges, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title(f"[Không gian] Canny\n{canny_sub}", color="#0b5394")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(notch_res["edges"], cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title(f"[Fourier] Notch Reject + Freq-LoG\n{notch_sub}", color="#990000", fontweight="bold")
    axes[1, 2].axis("off")

    fig.suptitle("Ưu thế đặc thù của Miền Fourier trên ảnh nhiễu tuần hoàn", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_runtime_scaling(
    kernel_sizes: List[int],
    spatial_k_ms: List[float],
    fft_k_ms: List[float],
    image_sizes: List[int],
    runtime_by_algo: Dict[str, List[float]],
    out_path: Path,
) -> None:
    """Vẽ 2 biểu đồ hiệu năng tính toán: (A) Theo kích thước kernel, (B) Theo kích thước ảnh."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    # Panel A: Kernel size scaling trên cùng ảnh 256x256
    ax1.plot(kernel_sizes, spatial_k_ms, "o-", color="#0b5394", linewidth=2.0, label="Tích chập không gian O(N²·K²)")
    ax1.plot(kernel_sizes, fft_k_ms, "s--", color="#cc0000", linewidth=2.0, label="Nhân phổ Fourier FFT O(N²·log N)")
    ax1.set_title("A. Thời gian lọc theo kích thước Kernel (ảnh 256×256)", fontweight="bold")
    ax1.set_xlabel("Kích thước mặt nạ K (K×K)")
    ax1.set_ylabel("Thời gian thực thi trung bình (ms)")
    ax1.set_xticks(kernel_sizes)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Panel B: Image size scaling
    palette = {
        "Spatial Sobel (3×3)": ("#1f77b4", "o-"),
        "Spatial LoG (9×9)": ("#2ca02c", "s-"),
        "Spatial Canny": ("#0b5394", "^-"),
        "Fourier GHPF": ("#ff7f0e", "d--"),
        "Fourier LoG": ("#cc0000", "P--"),
    }
    for name, vals in runtime_by_algo.items():
        color, fmt = palette.get(name, ("black", "o-"))
        ax2.plot(image_sizes, vals, fmt, color=color, linewidth=1.8, label=name)
    ax2.set_title("B. Thời gian thực thi theo kích thước ảnh (N×N)", fontweight="bold")
    ax2.set_xlabel("Kích thước ảnh N (pixel)")
    ax2.set_ylabel("Thời gian thực thi trung bình (ms)")
    ax2.set_xticks(image_sizes)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    fig.suptitle("So sánh hiệu năng tính toán: Miền Không gian vs Miền Fourier (100% NumPy tự cài đặt)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
