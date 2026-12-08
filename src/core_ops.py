"""Các phép toán xử lý ảnh cơ bản tự cài đặt hoàn toàn bằng NumPy thuần.

Không sử dụng OpenCV, SciPy hay scikit-image.
"""

from __future__ import annotations

import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB/RGBA hoặc ảnh xám sang mảng float64 2D trong [0, 255]."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    raise ValueError(f"Định dạng ảnh không hợp lệ: shape={arr.shape}")


def pad_image(
    image: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    mode: str = "reflect",
    constant_value: float = 0.0,
) -> np.ndarray:
    """Tự cài đặt đệm biên 2D với các chế độ: 'zero', 'replicate', 'reflect'."""
    img = np.asarray(image)
    h, w = img.shape
    out_h = h + pad_top + pad_bottom
    out_w = w + pad_left + pad_right
    out = np.full((out_h, out_w), constant_value, dtype=img.dtype)
    out[pad_top : pad_top + h, pad_left : pad_left + w] = img

    if mode == "zero":
        return out

    if mode == "replicate":
        if pad_top > 0:
            out[:pad_top, pad_left : pad_left + w] = img[0:1, :]
        if pad_bottom > 0:
            out[pad_top + h :, pad_left : pad_left + w] = img[-1:, :]
        if pad_left > 0:
            out[:, :pad_left] = out[:, pad_left : pad_left + 1]
        if pad_right > 0:
            out[:, pad_left + w :] = out[:, pad_left + w - 1 : pad_left + w]
        return out

    if mode == "reflect":
        # Tạo chỉ số phản xạ gương tổng quát cho mọi kích thước padding
        row_idx = _reflect_indices(h, pad_top, pad_bottom)
        col_idx = _reflect_indices(w, pad_left, pad_right)
        return img[np.ix_(row_idx, col_idx)].copy()

    raise ValueError(f"Chế độ padding không được hỗ trợ: {mode}")


def _reflect_indices(length: int, pad_before: int, pad_after: int) -> np.ndarray:
    """Tạo chỉ số phản xạ gương an toàn cho cả padding lớn hơn kích thước ảnh."""
    if length <= 1:
        return np.zeros(length + pad_before + pad_after, dtype=np.int64)
    idx = np.arange(-pad_before, length + pad_after, dtype=np.int64)
    period = 2 * (length - 1)
    idx = np.mod(idx, period)
    idx = np.where(idx >= length, period - idx, idx)
    return idx


def correlate2d(image: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Tương quan chéo 2D tự cài đặt (vector hoá theo phần tử kernel)."""
    img = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)
    h, w = img.shape
    kh, kw = ker.shape

    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    padded = pad_image(img, pad_top, pad_bottom, pad_left, pad_right, mode=mode)
    out = np.zeros((h, w), dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            weight = ker[i, j]
            if weight != 0.0:
                out += weight * padded[i : i + h, j : j + w]
    return out


def convolve2d(image: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Tích chập 2D rời rạc tự cài đặt: (f * k)(x, y) = sum k(s, t) f(x - s, y - t)."""
    ker_flipped = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]
    return correlate2d(image, ker_flipped, mode=mode)


def convolve2d_full(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Tích chập tuyến tính đầy đủ (full) kích thước (H+Kh-1, W+Kw-1) với zero-padding."""
    img = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]
    h, w = img.shape
    kh, kw = ker.shape
    out_h = h + kh - 1
    out_w = w + kw - 1

    padded = pad_image(img, kh - 1, kh - 1, kw - 1, kw - 1, mode="zero")
    out = np.zeros((out_h, out_w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            weight = ker[i, j]
            if weight != 0.0:
                out += weight * padded[i : i + out_h, j : j + out_w]
    return out


def gaussian_kernel_2d(size: int, sigma: float) -> np.ndarray:
    """Tạo mặt nạ Gaussian 2D chuẩn hoá tổng bằng 1."""
    if size % 2 == 0 or size < 1:
        raise ValueError("Kích thước kernel Gaussian phải là số nguyên dương lẻ.")
    if sigma <= 0:
        raise ValueError("sigma phải lớn hơn 0.")
    radius = size // 2
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel


def log_kernel_2d(size: int, sigma: float) -> np.ndarray:
    """Tạo mặt nạ Laplacian of Gaussian (LoG) có tổng bằng 0 (zero-mean)."""
    if size % 2 == 0 or size < 3:
        raise ValueError("Kích thước kernel LoG phải là số lẻ >= 3.")
    if sigma <= 0:
        raise ValueError("sigma phải lớn hơn 0.")
    radius = size // 2
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    r2 = xx**2 + yy**2
    sigma2 = sigma**2
    norm = 2.0 * np.pi * (sigma**6)
    kernel = ((r2 - 2.0 * sigma2) / norm) * np.exp(-r2 / (2.0 * sigma2))
    # Đảm bảo đáp ứng trên vùng phẳng bằng 0 tuyệt đối
    kernel -= np.mean(kernel)
    return kernel


def normalize_to_unit(arr: np.ndarray) -> np.ndarray:
    """Chuẩn hoá mảng về đoạn [0.0, 1.0]."""
    a = np.asarray(arr, dtype=np.float64)
    lo = float(np.min(a))
    hi = float(np.max(a))
    if hi - lo < 1e-12:
        return np.zeros_like(a, dtype=np.float64)
    return (a - lo) / (hi - lo)


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Chuẩn hoá mảng về ảnh uint8 [0, 255]."""
    return np.clip(np.round(normalize_to_unit(arr) * 255.0), 0, 255).astype(np.uint8)
