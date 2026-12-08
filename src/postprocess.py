"""Các thuật toán hậu xử lý biên tự cài đặt hoàn toàn bằng NumPy thuần:
- Ngưỡng tự động Otsu
- Ngưỡng phân vị (Percentile)
- Triệt tiêu cực đại cục bộ (Non-Maximum Suppression - NMS)
- Ngưỡng kép & theo vết trễ (Double Thresholding + Hysteresis BFS)
- Phát hiện điểm cắt không (Zero-Crossing) cho đạo hàm bậc 2 (LoG)
"""

from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np

from .core_ops import normalize_to_unit


def otsu_threshold(magnitude: np.ndarray, ignore_zero: bool = False) -> Tuple[float, np.ndarray]:
    """Tự cài đặt thuật toán Otsu cực đại hoá phương sai giữa hai lớp.

    Trả về (nguong_thuc, anh_nhi_phan_uint8).
    """
    mag = np.asarray(magnitude, dtype=np.float64)
    lo = float(np.min(mag))
    hi = float(np.max(mag))
    if hi - lo < 1e-12:
        return 0.0, np.zeros(mag.shape, dtype=np.uint8)

    if ignore_zero:
        valid = mag[mag > lo + 1e-12]
        if valid.size == 0:
            return 0.0, np.zeros(mag.shape, dtype=np.uint8)
        scaled = np.clip(np.round((valid - lo) / (hi - lo) * 255.0), 0, 255).astype(np.int64)
    else:
        scaled = np.clip(np.round((mag - lo) / (hi - lo) * 255.0), 0, 255).astype(np.int64).ravel()

    hist = np.bincount(scaled, minlength=256).astype(np.float64)
    total = float(np.sum(hist))
    if total == 0.0:
        return 0.0, np.zeros(mag.shape, dtype=np.uint8)

    probs = hist / total
    bins = np.arange(256, dtype=np.float64)

    omega0 = np.cumsum(probs)
    omega1 = 1.0 - omega0
    mu_cum = np.cumsum(probs * bins)
    mu_total = mu_cum[-1]

    # Phương sai giữa hai lớp: sigma_b^2(t) = (mu_T * omega0(t) - mu_cum(t))^2 / (omega0(t) * omega1(t))
    denom = omega0 * omega1
    valid_t = denom > 1e-12
    between_var = np.zeros(256, dtype=np.float64)
    between_var[valid_t] = ((mu_total * omega0[valid_t] - mu_cum[valid_t]) ** 2) / denom[valid_t]

    best_bin = int(np.argmax(between_var))
    # Dùng tâm giữa bin best_bin và best_bin + 1 để tránh nhận nhầm nhiễu dấu phẩy động (~1e-13) quanh 0
    thresh_val = lo + ((best_bin + 0.5) / 255.0) * (hi - lo)
    binary = (mag > thresh_val).astype(np.uint8)
    return thresh_val, binary


def percentile_threshold(magnitude: np.ndarray, percentile: float = 88.0) -> Tuple[float, np.ndarray]:
    """Ngưỡng hoá theo phân vị tự cài đặt bằng sắp xếp mảng."""
    mag = np.asarray(magnitude, dtype=np.float64)
    flat = np.sort(mag.ravel())
    if flat.size == 0:
        return 0.0, np.zeros(mag.shape, dtype=np.uint8)
    idx = int(np.clip(round((percentile / 100.0) * (flat.size - 1)), 0, flat.size - 1))
    thresh = float(flat[idx])
    binary = (mag > thresh).astype(np.uint8)
    return thresh, binary


def non_maximum_suppression(magnitude: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    """Triệt tiêu không cực đại (NMS) theo 4 hướng lượng tử hoá (0°, 45°, 90°, 135°).

    Hệ toạ độ ảnh: trục x tăng sang phải (cột), trục y tăng xuống dưới (hàng).
    """
    mag = np.asarray(magnitude, dtype=np.float64)
    h, w = mag.shape
    out = np.zeros((h, w), dtype=np.float64)
    if h < 3 or w < 3:
        return out

    angle = (np.rad2deg(angle_rad) % 180.0)[1:-1, 1:-1]
    center = mag[1:-1, 1:-1]

    # Hướng 0°: ngang (trái - phải)
    dir0 = (angle < 22.5) | (angle >= 157.5)
    keep0 = dir0 & (center >= mag[1:-1, :-2]) & (center >= mag[1:-1, 2:])

    # Hướng 45°: chéo chính (trên-trái <-> dưới-phải, vì y tăng xuống dưới)
    dir45 = (angle >= 22.5) & (angle < 67.5)
    keep45 = dir45 & (center >= mag[:-2, :-2]) & (center >= mag[2:, 2:])

    # Hướng 90°: dọc (trên - dưới)
    dir90 = (angle >= 67.5) & (angle < 112.5)
    keep90 = dir90 & (center >= mag[:-2, 1:-1]) & (center >= mag[2:, 1:-1])

    # Hướng 135°: chéo phụ (trên-phải <-> dưới-trái)
    dir135 = (angle >= 112.5) & (angle < 157.5)
    keep135 = dir135 & (center >= mag[:-2, 2:]) & (center >= mag[2:, :-2])

    keep = keep0 | keep45 | keep90 | keep135
    out[1:-1, 1:-1] = np.where(keep, center, 0.0)
    return out


def hysteresis_thresholding(
    nms_magnitude: np.ndarray,
    low_threshold: float,
    high_threshold: float,
) -> np.ndarray:
    """Ngưỡng kép và theo vết liên thông 8-lân cận (Hysteresis Edge Tracking) bằng BFS."""
    mag = np.asarray(nms_magnitude, dtype=np.float64)
    h, w = mag.shape
    strong = mag >= high_threshold
    weak = (mag >= low_threshold) & (~strong)

    edges = strong.astype(np.uint8)
    visited = strong.copy()

    queue: deque[Tuple[int, int]] = deque(zip(*np.nonzero(strong)))
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    while queue:
        r, c = queue.popleft()
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and weak[nr, nc]:
                visited[nr, nc] = True
                edges[nr, nc] = 1
                queue.append((nr, nc))

    return edges


def zero_crossing_edges(response: np.ndarray, threshold_ratio: float = 0.08) -> np.ndarray:
    """Phát hiện điểm cắt không (Zero-Crossing) từ ảnh đạo hàm bậc 2 (LoG).

    Xét 4 cặp đối xứng qua điểm trung tâm (ngang, dọc, 2 chéo) hoặc lân cận liền kề,
    chọn điểm gần 0 hơn để biên mảnh ~1 pixel và lọc bỏ nhiễu nhỏ bằng ngưỡng độ dốc.
    """
    resp = np.asarray(response, dtype=np.float64)
    h, w = resp.shape
    edges = np.zeros((h, w), dtype=np.uint8)
    max_abs = float(np.max(np.abs(resp)))
    if max_abs < 1e-12:
        return edges
    thresh = threshold_ratio * max_abs

    # Kiểm tra đổi dấu giữa cặp pixel liền kề theo chiều ngang và chiều dọc
    # Ngang: (r, c) và (r, c+1)
    a = resp[:, :-1]
    b = resp[:, 1:]
    cross_h = ((a * b) < 0.0) & (np.abs(a - b) >= thresh)
    pick_left = cross_h & (np.abs(a) <= np.abs(b))
    pick_right = cross_h & (~pick_left)
    edges[:, :-1] |= pick_left.astype(np.uint8)
    edges[:, 1:] |= pick_right.astype(np.uint8)

    # Dọc: (r, c) và (r+1, c)
    c_top = resp[:-1, :]
    c_bot = resp[1:, :]
    cross_v = ((c_top * c_bot) < 0.0) & (np.abs(c_top - c_bot) >= thresh)
    pick_top = cross_v & (np.abs(c_top) <= np.abs(c_bot))
    pick_bot = cross_v & (~pick_top)
    edges[:-1, :] |= pick_top.astype(np.uint8)
    edges[1:, :] |= pick_bot.astype(np.uint8)

    # Trường hợp điểm nằm đúng tại 0 nhưng hai bên trái dấu đủ lớn
    exact_zero = np.abs(resp[1:-1, 1:-1]) < 1e-12
    opp_h = (resp[1:-1, :-2] * resp[1:-1, 2:] < 0.0) & (np.abs(resp[1:-1, :-2] - resp[1:-1, 2:]) >= thresh)
    opp_v = (resp[:-2, 1:-1] * resp[2:, 1:-1] < 0.0) & (np.abs(resp[:-2, 1:-1] - resp[2:, 1:-1]) >= thresh)
    edges[1:-1, 1:-1] |= (exact_zero & (opp_h | opp_v)).astype(np.uint8)

    return edges


def binarize_magnitude(
    magnitude: np.ndarray,
    mode: str = "otsu",
    percentile: float = 88.0,
    fixed_ratio: float = 0.25,
) -> Tuple[float, np.ndarray]:
    """Chuyển bản đồ biên độ liên tục sang ảnh biên nhị phân theo chế độ chọn."""
    if mode == "otsu":
        return otsu_threshold(magnitude)
    if mode == "percentile":
        return percentile_threshold(magnitude, percentile=percentile)
    if mode == "fixed":
        norm = normalize_to_unit(magnitude)
        return fixed_ratio, (norm > fixed_ratio).astype(np.uint8)
    raise ValueError(f"Chế độ ngưỡng không hợp lệ: {mode}")
