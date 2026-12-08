"""Các thuật toán phát hiện biên trong MIỀN KHÔNG GIAN (Spatial Domain)
tự cài đặt 100% từ đầu bằng NumPy thuần.

Bao gồm:
- Đạo hàm bậc 1: Sobel, Prewitt, Scharr
- Đạo hàm bậc 2: Laplacian, LoG (Laplacian of Gaussian + Zero-Crossing)
- Đa bước chuẩn: Canny (Gaussian -> Gradient -> NMS -> Double Threshold -> Hysteresis)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .core_ops import convolve2d, gaussian_kernel_2d, log_kernel_2d
from .postprocess import (
    binarize_magnitude,
    hysteresis_thresholding,
    non_maximum_suppression,
    otsu_threshold,
    zero_crossing_edges,
)

# Các mặt nạ đạo hàm chuẩn
SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
SOBEL_Y = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64)

PREWITT_X = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
PREWITT_Y = np.array([[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)

SCHARR_X = np.array([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=np.float64)
SCHARR_Y = np.array([[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]], dtype=np.float64)

LAPLACIAN_4 = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
LAPLACIAN_8 = np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)


def _gradient_edge_detector(
    image: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    threshold_mode: str = "otsu",
    apply_nms: bool = False,
    smooth_sigma: float = 0.0,
) -> Dict[str, Any]:
    """Khung chung cho các toán tử Gradient bậc 1 (Sobel, Prewitt, Scharr)."""
    img = np.asarray(image, dtype=np.float64)
    if smooth_sigma > 0.0:
        ksize = max(3, int(2 * round(3.0 * smooth_sigma) + 1))
        img = convolve2d(img, gaussian_kernel_2d(ksize, smooth_sigma), mode="reflect")

    # Tích chập với mặt nạ đảo dấu hoặc tương quan: convolve2d lật kernel 180 độ,
    # nên truyền -kx, -ky để Gx = I(x+1) - I(x-1), Gy = I(y+1) - I(y-1).
    gx = convolve2d(img, -kx, mode="reflect")
    gy = convolve2d(img, -ky, mode="reflect")
    magnitude = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)

    mag_for_thresh = non_maximum_suppression(magnitude, angle) if apply_nms else magnitude
    thresh, edges = binarize_magnitude(mag_for_thresh, mode=threshold_mode)

    return {
        "edges": edges,
        "magnitude": magnitude,
        "nms_magnitude": mag_for_thresh,
        "gx": gx,
        "gy": gy,
        "angle": angle,
        "threshold": thresh,
    }


def sobel_edge(
    image: np.ndarray,
    threshold_mode: str = "otsu",
    apply_nms: bool = True,
    smooth_sigma: float = 0.0,
) -> Dict[str, Any]:
    """Phát hiện biên Sobel miền không gian."""
    return _gradient_edge_detector(
        image, SOBEL_X, SOBEL_Y, threshold_mode=threshold_mode, apply_nms=apply_nms, smooth_sigma=smooth_sigma
    )


def prewitt_edge(
    image: np.ndarray,
    threshold_mode: str = "otsu",
    apply_nms: bool = True,
    smooth_sigma: float = 0.0,
) -> Dict[str, Any]:
    """Phát hiện biên Prewitt miền không gian."""
    return _gradient_edge_detector(
        image, PREWITT_X, PREWITT_Y, threshold_mode=threshold_mode, apply_nms=apply_nms, smooth_sigma=smooth_sigma
    )


def scharr_edge(
    image: np.ndarray,
    threshold_mode: str = "otsu",
    apply_nms: bool = True,
    smooth_sigma: float = 0.0,
) -> Dict[str, Any]:
    """Phát hiện biên Scharr miền không gian (tối ưu bất biến xoay)."""
    return _gradient_edge_detector(
        image, SCHARR_X, SCHARR_Y, threshold_mode=threshold_mode, apply_nms=apply_nms, smooth_sigma=smooth_sigma
    )


def laplacian_edge(
    image: np.ndarray,
    use_8_neighbor: bool = True,
    threshold_mode: str = "otsu",
) -> Dict[str, Any]:
    """Phát hiện biên Laplacian bậc 2 (4-lân cận hoặc 8-lân cận)."""
    kernel = LAPLACIAN_8 if use_8_neighbor else LAPLACIAN_4
    response = convolve2d(image, kernel, mode="reflect")
    magnitude = np.abs(response)
    thresh, edges = binarize_magnitude(magnitude, mode=threshold_mode)
    return {
        "edges": edges,
        "magnitude": magnitude,
        "response": response,
        "threshold": thresh,
    }


def log_edge(
    image: np.ndarray,
    sigma: float = 1.4,
    kernel_size: Optional[int] = None,
    zero_cross_thresh_ratio: float = 0.12,
) -> Dict[str, Any]:
    """Phát hiện biên Laplacian of Gaussian (LoG) + phát hiện điểm cắt không (Zero-Crossing)."""
    if kernel_size is None:
        kernel_size = max(5, int(2 * round(3.0 * sigma) + 1))
    kernel = log_kernel_2d(kernel_size, sigma)
    response = convolve2d(image, kernel, mode="reflect")
    edges = zero_crossing_edges(response, threshold_ratio=zero_cross_thresh_ratio)
    return {
        "edges": edges,
        "magnitude": np.abs(response),
        "response": response,
        "kernel_size": kernel_size,
        "sigma": sigma,
    }


def canny_edge(
    image: np.ndarray,
    sigma: float = 1.4,
    kernel_size: Optional[int] = None,
    low_ratio: float = 0.4,
    high_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Phát hiện biên Canny đầy đủ 5 bước tự cài đặt từ đầu:
    1. Làm mượt Gaussian
    2. Tính Gradient (độ lớn & hướng) bằng Sobel
    3. Triệt tiêu không cực đại (NMS)
    4. Xác định ngưỡng kép (tự động Otsu trên điểm NMS dương nếu không truyền high_threshold)
    5. Theo vết liên thông trễ (Hysteresis BFS)
    """
    img = np.asarray(image, dtype=np.float64)
    if kernel_size is None:
        kernel_size = max(5, int(2 * round(3.0 * sigma) + 1))

    # Bước 1: Lọc Gaussian làm mượt
    smoothed = convolve2d(img, gaussian_kernel_2d(kernel_size, sigma), mode="reflect")

    # Bước 2: Gradient Sobel
    gx = convolve2d(smoothed, -SOBEL_X, mode="reflect")
    gy = convolve2d(smoothed, -SOBEL_Y, mode="reflect")
    magnitude = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)

    # Bước 3: Triệt tiêu cực đại cục bộ
    nms = non_maximum_suppression(magnitude, angle)

    # Bước 4: Ngưỡng kép tự động bằng Otsu trên toàn bộ bản đồ độ lớn gradient
    if high_threshold is None:
        otsu_val, _ = otsu_threshold(magnitude, ignore_zero=False)
        high_t = max(otsu_val, 1e-6)
    else:
        high_t = float(high_threshold)
    low_t = low_ratio * high_t

    # Bước 5: Hysteresis tracking
    edges = hysteresis_thresholding(nms, low_threshold=low_t, high_threshold=high_t)

    return {
        "edges": edges,
        "magnitude": magnitude,
        "nms_magnitude": nms,
        "smoothed": smoothed,
        "gx": gx,
        "gy": gy,
        "angle": angle,
        "low_threshold": low_t,
        "high_threshold": high_t,
    }
