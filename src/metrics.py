"""Các chỉ số đánh giá định lượng và đo hiệu năng tự cài đặt 100% từ đầu bằng NumPy thuần:
- Exact Euclidean Distance Transform (EDT) theo thuật toán bao dưới parabol Felzenszwalb-Huttenlocher O(H*W)
- Pratt's Figure of Merit (PFOM)
- Precision, Recall, F1-Score (Dice), IoU (hỗ trợ cả khớp chính xác tol=0 và dung sai tol=1px)
- PSNR (đánh giá mức độ nhiễu)
- Benchmark thời gian thực thi (ms)
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Tuple

import numpy as np

_INF = 1e18


def _edt_1d_parabolic(f: np.ndarray) -> np.ndarray:
    """Biến đổi khoảng cách Euclid bình phương 1D chính xác trong O(N) (Felzenszwalb & Huttenlocher)."""
    n = f.shape[0]
    finite_idx = np.flatnonzero(f < _INF * 0.5)
    if finite_idx.size == 0:
        return np.full(n, _INF, dtype=np.float64)

    v = np.empty(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)

    k = 0
    first = int(finite_idx[0])
    v[0] = first
    z[0] = -_INF
    z[1] = _INF

    for q in finite_idx[1:]:
        q_int = int(q)
        fq = float(f[q_int])
        vk = int(v[k])
        s = ((fq + q_int * q_int) - (float(f[vk]) + vk * vk)) / (2.0 * (q_int - vk))
        while s <= z[k]:
            k -= 1
            vk = int(v[k])
            s = ((fq + q_int * q_int) - (float(f[vk]) + vk * vk)) / (2.0 * (q_int - vk))
        k += 1
        v[k] = q_int
        z[k] = s
        z[k + 1] = _INF

    out = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        vk = int(v[k])
        diff = q - vk
        out[q] = diff * diff + float(f[vk])
    return out


def exact_euclidean_distance_transform(binary_mask: np.ndarray) -> np.ndarray:
    """Tính khoảng cách Euclid chính xác từ mọi pixel tới pixel biên gần nhất (mask == 1).

    Độ phức tạp O(H * W), không dùng scipy.ndimage.distance_transform_edt.
    """
    mask = np.asarray(binary_mask, dtype=bool)
    h, w = mask.shape
    if not np.any(mask):
        return np.full((h, w), np.inf, dtype=np.float64)

    # Bước 1: Quét dọc 2 chiều tính khoảng cách theo cột tới pixel biên gần nhất
    d_col = np.where(mask, 0.0, _INF)
    for r in range(1, h):
        d_col[r] = np.minimum(d_col[r], d_col[r - 1] + 1.0)
    for r in range(h - 2, -1, -1):
        d_col[r] = np.minimum(d_col[r], d_col[r + 1] + 1.0)

    g = np.where(d_col < _INF * 0.5, d_col * d_col, _INF)

    # Bước 2: Bao dưới parabol 1D theo từng hàng
    d2 = np.empty((h, w), dtype=np.float64)
    for r in range(h):
        d2[r] = _edt_1d_parabolic(g[r])

    return np.sqrt(np.maximum(d2, 0.0))


def pratt_fom(pred_edges: np.ndarray, gt_edges: np.ndarray, alpha: float = 1.0 / 9.0) -> float:
    """Chỉ số Pratt's Figure of Merit (PFOM) đo đồng thời độ đầy đủ và độ chính xác vị trí biên.

    PFOM = (1 / max(N_I, N_A)) * sum_{i=1}^{N_A} 1 / (1 + alpha * d_i^2)
    Giá trị thuộc [0, 1], càng gần 1 càng tốt.
    """
    pred = np.asarray(pred_edges, dtype=bool)
    gt = np.asarray(gt_edges, dtype=bool)
    n_i = int(np.sum(gt))
    n_a = int(np.sum(pred))
    if n_i == 0 and n_a == 0:
        return 1.0
    if n_i == 0 or n_a == 0:
        return 0.0

    dist_to_gt = exact_euclidean_distance_transform(gt)
    d_pred = dist_to_gt[pred]
    score = float(np.sum(1.0 / (1.0 + alpha * (d_pred**2)))) / float(max(n_i, n_a))
    return score


def evaluate_edge_map(
    pred_edges: np.ndarray,
    gt_edges: np.ndarray,
    tolerance: float = 1.0,
) -> Dict[str, float]:
    """Đánh giá đầy đủ bản đồ biên dự đoán so với Ground Truth.

    Trả về Precision, Recall, F1 (cả khớp chính xác tol=0 và dung sai tol=1px), IoU, PFOM, và tỷ lệ pixel biên.
    """
    pred = np.asarray(pred_edges, dtype=bool)
    gt = np.asarray(gt_edges, dtype=bool)

    n_pred = int(np.sum(pred))
    n_gt = int(np.sum(gt))

    # Khớp chính xác pixel-to-pixel (tol = 0)
    tp_exact = int(np.sum(pred & gt))
    fp_exact = n_pred - tp_exact
    fn_exact = n_gt - tp_exact
    prec_exact = tp_exact / n_pred if n_pred > 0 else 0.0
    rec_exact = tp_exact / n_gt if n_gt > 0 else 0.0
    f1_exact = (
        2.0 * prec_exact * rec_exact / (prec_exact + rec_exact)
        if (prec_exact + rec_exact) > 0
        else 0.0
    )
    union_exact = tp_exact + fp_exact + fn_exact
    iou_exact = tp_exact / union_exact if union_exact > 0 else 0.0

    # Khớp có dung sai vị trí (mặc định 1 pixel, chuẩn đánh giá phát hiện biên BSDS)
    dist_to_gt = exact_euclidean_distance_transform(gt)
    dist_to_pred = exact_euclidean_distance_transform(pred)

    tp_pred_tol = int(np.sum(pred & (dist_to_gt <= tolerance + 1e-9)))
    tp_gt_tol = int(np.sum(gt & (dist_to_pred <= tolerance + 1e-9)))
    prec_tol = tp_pred_tol / n_pred if n_pred > 0 else 0.0
    rec_tol = tp_gt_tol / n_gt if n_gt > 0 else 0.0
    f1_tol = (
        2.0 * prec_tol * rec_tol / (prec_tol + rec_tol)
        if (prec_tol + rec_tol) > 0
        else 0.0
    )

    # PFOM (tận dụng lại dist_to_gt đã tính)
    if n_gt == 0 or n_pred == 0:
        pfom = 0.0
    else:
        d_pred = dist_to_gt[pred]
        pfom = float(np.sum(1.0 / (1.0 + (1.0 / 9.0) * (d_pred**2)))) / float(max(n_gt, n_pred))

    edge_density = n_pred / float(pred.size)
    return {
        "precision_exact": prec_exact,
        "recall_exact": rec_exact,
        "f1_exact": f1_exact,
        "iou_exact": iou_exact,
        "precision_tol1": prec_tol,
        "recall_tol1": rec_tol,
        "f1_tol1": f1_tol,
        "pfom": pfom,
        "edge_pixels": float(n_pred),
        "gt_pixels": float(n_gt),
        "edge_density": edge_density,
    }


def psnr(clean: np.ndarray, noisy: np.ndarray, max_val: float = 255.0) -> float:
    """Tính tỷ số tín hiệu trên nhiễu đỉnh (PSNR, dB)."""
    c = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noisy, dtype=np.float64)
    mse = float(np.mean((c - n) ** 2))
    if mse < 1e-12:
        return float("inf")
    return 10.0 * float(np.log10((max_val**2) / mse))


def benchmark_function(fn: Callable[[], object], runs: int = 5, warmup: int = 1) -> Tuple[float, float]:
    """Đo thời gian chạy trung bình và độ lệch chuẩn (ms) bằng time.perf_counter."""
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))
