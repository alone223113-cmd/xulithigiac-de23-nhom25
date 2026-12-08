"""Các thuật toán phát hiện biên trong MIỀN FOURIER / TẦN SỐ (Frequency Domain)
tự cài đặt 100% từ đầu trên nền Cooley-Tukey FFT 2D (`src/fft_scratch.py`).

Bao gồm:
- Bộ lọc thông cao: Ideal (IHPF), Butterworth (BHPF), Gaussian (GHPF)
- Bộ lọc thông dải kháng nhiễu: Gaussian Band-Pass (GBPF)
- Toán tử tương đương miền tần số: Freq-Sobel, Freq-LoG (Laplacian of Gaussian giải tích trong miền tần số)
- Lọc chặn dải tự động (Notch Reject) + phát hiện biên cho ảnh nhiễu tuần hoàn
- Tích chập 2D bằng FFT (`convolve2d_fft`) để so sánh trực tiếp Định lý tích chập & hiệu năng
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .core_ops import convolve2d, pad_image
from .fft_scratch import fft2d, fftshift, ifft2d, ifftshift, log_magnitude_spectrum, next_power_of_two
from .postprocess import (
    binarize_magnitude,
    non_maximum_suppression,
    zero_crossing_edges,
)
from .spatial import SOBEL_X, SOBEL_Y


def _prepare_padded_image(
    image: np.ndarray,
    pad_mode: str = "reflect",
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Đệm ảnh (H, W) lên kích thước (P, Q) là luỹ thừa của 2 >= 2*H, 2*W.

    Sử dụng reflect padding đối xứng để loại bỏ đồng thời:
    1. Lỗi tích chập vòng (wrap-around error)
    2. Bậc nhảy nhân tạo ở 4 cạnh ảnh khi đệm 0.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    p = next_power_of_two(2 * h)
    q = next_power_of_two(2 * w)
    pad_top = (p - h) // 2
    pad_bottom = p - h - pad_top
    pad_left = (q - w) // 2
    pad_right = q - w - pad_left
    padded = pad_image(img, pad_top, pad_bottom, pad_left, pad_right, mode=pad_mode)
    return padded, (pad_top, pad_top + h, pad_left, pad_left + w)


def distance_grid(p: int, q: int) -> np.ndarray:
    """Tính lưới khoảng cách D(u, v) tới tâm phổ (P/2, Q/2)."""
    u = np.arange(p, dtype=np.float64) - (p / 2.0)
    v = np.arange(q, dtype=np.float64) - (q / 2.0)
    vv, uu = np.meshgrid(v, u)
    return np.hypot(uu, vv)


def ideal_hpf_mask(p: int, q: int, d0: float) -> np.ndarray:
    """Bộ lọc thông cao lý tưởng (Ideal High-Pass Filter - IHPF)."""
    d = distance_grid(p, q)
    return (d > d0).astype(np.float64)


def butterworth_hpf_mask(p: int, q: int, d0: float, order: int = 2) -> np.ndarray:
    """Bộ lọc thông cao Butterworth bậc n (Butterworth High-Pass Filter - BHPF)."""
    d = distance_grid(p, q)
    mask = np.zeros((p, q), dtype=np.float64)
    nonzero = d > 1e-12
    ratio = d0 / d[nonzero]
    # Giới hạn số mũ để tránh tràn số khi bậc n lớn
    exp_val = np.clip(2.0 * order * np.log(np.maximum(ratio, 1e-30)), -700.0, 700.0)
    mask[nonzero] = 1.0 / (1.0 + np.exp(exp_val))
    return mask


def gaussian_hpf_mask(p: int, q: int, d0: float) -> np.ndarray:
    """Bộ lọc thông cao Gaussian (Gaussian High-Pass Filter - GHPF)."""
    d = distance_grid(p, q)
    return 1.0 - np.exp(-(d**2) / (2.0 * (d0**2)))


def gaussian_bandpass_mask(p: int, q: int, d_low: float, d_high: float) -> np.ndarray:
    """Bộ lọc thông dải Gaussian: giữ dải tần số biên, cắt thành phần DC và nhiễu tần số rất cao."""
    d = distance_grid(p, q)
    hpf = 1.0 - np.exp(-(d**2) / (2.0 * (d_low**2)))
    lpf = np.exp(-(d**2) / (2.0 * (d_high**2)))
    return hpf * lpf


def notch_reject_mask(
    p: int,
    q: int,
    peak_coords: List[Tuple[int, int]],
    radius: float = 10.0,
    order: int = 2,
) -> np.ndarray:
    """Tạo mặt nạ lọc chặn dải Butterworth (Notch Reject Filter) tại các cặp đỉnh đối xứng tâm."""
    u = np.arange(p, dtype=np.float64)
    v = np.arange(q, dtype=np.float64)
    vv, uu = np.meshgrid(v, u)
    cu, cv = p / 2.0, q / 2.0

    mask = np.ones((p, q), dtype=np.float64)
    for pu, pv in peak_coords:
        # Đỉnh (pu, pv) và đỉnh đối xứng qua tâm phổ
        du = pu - cu
        dv = pv - cv
        for su, sv in ((cu + du, cv + dv), (cu - du, cv - dv)):
            dk = np.hypot(uu - su, vv - sv)
            notch = np.zeros((p, q), dtype=np.float64)
            nz = dk > 1e-12
            ratio = radius / dk[nz]
            exp_val = np.clip(2.0 * order * np.log(np.maximum(ratio, 1e-30)), -700.0, 700.0)
            notch[nz] = 1.0 / (1.0 + np.exp(exp_val))
            mask *= notch
    return mask


def detect_periodic_noise_peaks(
    spectrum_shifted: np.ndarray,
    exclude_center_radius: float = 16.0,
    axis_margin: int = 4,
    z_thresh: float = 4.5,
    max_peaks: int = 8,
) -> List[Tuple[int, int]]:
    """Tự động phát hiện các cặp đỉnh phổ nhiễu tuần hoàn nằm ngoài vùng DC và hai trục chính."""
    p, q = spectrum_shifted.shape
    log_mag = log_magnitude_spectrum(spectrum_shifted)
    # Tính trung bình cục bộ bằng kernel hộp 15x15 tự cài đặt để nổi bật đỉnh nhiễu đơn sắc
    box = np.ones((15, 15), dtype=np.float64) / 225.0
    local_mean = convolve2d(log_mag, box, mode="reflect")
    prominence = log_mag - local_mean

    # Loại vùng tần số thấp trung tâm và hai trục u = P/2, v = Q/2 (mang năng lượng biên ngang/dọc)
    d = distance_grid(p, q)
    cu, cv = p // 2, q // 2
    valid = d >= exclude_center_radius
    valid[max(0, cu - axis_margin) : min(p, cu + axis_margin + 1), :] = False
    valid[:, max(0, cv - axis_margin) : min(q, cv + axis_margin + 1)] = False

    # Chỉ lấy nửa trên phổ (u < cu) vì phổ thực đối xứng tâm -> mỗi cặp lấy 1 đại diện
    valid[cu:, :] = False

    vals = prominence[valid]
    if vals.size == 0:
        return []
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    thresh = mu + z_thresh * sd

    cand = np.where(valid, prominence, -np.inf)
    peaks: List[Tuple[int, int]] = []
    suppression_r = max(6, min(p, q) // 32)

    for _ in range(max_peaks):
        flat_idx = int(np.argmax(cand))
        peak_val = float(cand.ravel()[flat_idx])
        if peak_val < thresh:
            break
        pu, pv = divmod(flat_idx, q)
        peaks.append((pu, pv))
        # Triệt tiêu lân cận đỉnh vừa chọn (non-max suppression trong phổ)
        u0, u1 = max(0, pu - suppression_r), min(p, pu + suppression_r + 1)
        v0, v1 = max(0, pv - suppression_r), min(q, pv + suppression_r + 1)
        cand[u0:u1, v0:v1] = -np.inf

    return peaks


def convolve2d_fft(image: np.ndarray, kernel: np.ndarray, mode: str = "zero") -> np.ndarray:
    """Tích chập 2D tuyến tính thực hiện hoàn toàn trong miền Fourier bằng FFT tự cài đặt.

    Dùng để kiểm chứng Định lý tích chập (f * h <-> F * H) và đo hiệu năng theo kích thước kernel.
    """
    img = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)
    h, w = img.shape
    kh, kw = ker.shape

    if mode == "zero":
        p = next_power_of_two(h + kh - 1)
        q = next_power_of_two(w + kw - 1)
        img_pad = np.zeros((p, q), dtype=np.float64)
        img_pad[:h, :w] = img
        ker_pad = np.zeros((p, q), dtype=np.float64)
        ker_pad[:kh, :kw] = ker

        conv_full = np.real(ifft2d(fft2d(img_pad) * fft2d(ker_pad)))
        sy = kh // 2
        sx = kw // 2
        return conv_full[sy : sy + h, sx : sx + w]

    if mode == "reflect":
        pad_top = kh // 2
        pad_bottom = kh - 1 - pad_top
        pad_left = kw // 2
        pad_right = kw - 1 - pad_left
        img_ref = pad_image(img, pad_top, pad_bottom, pad_left, pad_right, mode="reflect")
        hr, wr = img_ref.shape
        p = next_power_of_two(hr + kh - 1)
        q = next_power_of_two(wr + kw - 1)

        img_pad = np.zeros((p, q), dtype=np.float64)
        img_pad[:hr, :wr] = img_ref
        ker_pad = np.zeros((p, q), dtype=np.float64)
        ker_pad[:kh, :kw] = ker

        conv_full = np.real(ifft2d(fft2d(img_pad) * fft2d(ker_pad)))
        sy = pad_top + (kh // 2)
        sx = pad_left + (kw // 2)
        return conv_full[sy : sy + h, sx : sx + w]

    raise ValueError(f"Chế độ mode không hỗ trợ cho convolve2d_fft: {mode}")


def fourier_hpf_edge(
    image: np.ndarray,
    filter_type: str = "gaussian",
    d0: float = 35.0,
    order: int = 2,
    threshold_mode: str = "otsu",
    pad_mode: str = "reflect",
) -> Dict[str, Any]:
    """Phát hiện biên trong miền Fourier bằng bộ lọc thông cao (IHPF / BHPF / GHPF)."""
    padded, (r0, r1, c0, c1) = _prepare_padded_image(image, pad_mode=pad_mode)
    p, q = padded.shape

    spec = fft2d(padded)
    spec_shifted = fftshift(spec)

    if filter_type == "ideal":
        h_mask = ideal_hpf_mask(p, q, d0)
    elif filter_type == "butterworth":
        h_mask = butterworth_hpf_mask(p, q, d0, order=order)
    elif filter_type == "gaussian":
        h_mask = gaussian_hpf_mask(p, q, d0)
    else:
        raise ValueError(f"Loại bộ lọc HPF không hợp lệ: {filter_type}")

    spec_filtered = spec_shifted * h_mask
    spatial_full = np.real(ifft2d(ifftshift(spec_filtered)))
    response = spatial_full[r0:r1, c0:c1]
    magnitude = np.abs(response)
    thresh, edges = binarize_magnitude(magnitude, mode=threshold_mode)

    return {
        "edges": edges,
        "magnitude": magnitude,
        "response": response,
        "threshold": thresh,
        "filter_mask": h_mask,
        "spectrum_orig_log": log_magnitude_spectrum(spec_shifted),
        "spectrum_filt_log": log_magnitude_spectrum(spec_filtered),
        "padded_shape": (p, q),
        "d0": d0,
        "order": order,
    }


def fourier_bandpass_edge(
    image: np.ndarray,
    d_low: float = 28.0,
    d_high: float = 95.0,
    threshold_mode: str = "otsu",
    pad_mode: str = "reflect",
) -> Dict[str, Any]:
    """Phát hiện biên miền Fourier bằng bộ lọc thông dải Gaussian (kháng nhiễu tần số cao)."""
    padded, (r0, r1, c0, c1) = _prepare_padded_image(image, pad_mode=pad_mode)
    p, q = padded.shape

    spec_shifted = fftshift(fft2d(padded))
    h_mask = gaussian_bandpass_mask(p, q, d_low=d_low, d_high=d_high)
    spec_filtered = spec_shifted * h_mask
    spatial_full = np.real(ifft2d(ifftshift(spec_filtered)))
    response = spatial_full[r0:r1, c0:c1]
    magnitude = np.abs(response)
    thresh, edges = binarize_magnitude(magnitude, mode=threshold_mode)

    return {
        "edges": edges,
        "magnitude": magnitude,
        "response": response,
        "threshold": thresh,
        "filter_mask": h_mask,
        "spectrum_orig_log": log_magnitude_spectrum(spec_shifted),
        "spectrum_filt_log": log_magnitude_spectrum(spec_filtered),
        "padded_shape": (p, q),
    }


def fourier_sobel_edge(
    image: np.ndarray,
    threshold_mode: str = "otsu",
    apply_nms: bool = True,
) -> Dict[str, Any]:
    """Toán tử Sobel thực hiện hoàn toàn trong miền Fourier (nhân phổ F với H_x, H_y)."""
    gx = convolve2d_fft(image, -SOBEL_X, mode="reflect")
    gy = convolve2d_fft(image, -SOBEL_Y, mode="reflect")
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


def fourier_log_edge(
    image: np.ndarray,
    sigma: float = 1.4,
    zero_cross_thresh_ratio: float = 0.12,
    pad_mode: str = "reflect",
) -> Dict[str, Any]:
    """Laplacian of Gaussian giải tích trực tiếp trong miền tần số:
    H_LoG(fu, fv) = -4 * pi^2 * (fu^2 + fv^2) * exp(-2 * pi^2 * sigma^2 * (fu^2 + fv^2))
    sau đó trích xuất điểm cắt không (Zero-Crossing) tương đương LoG miền không gian.
    """
    padded, (r0, r1, c0, c1) = _prepare_padded_image(image, pad_mode=pad_mode)
    p, q = padded.shape

    spec_shifted = fftshift(fft2d(padded))
    # Tần số chuẩn hoá fu in [-0.5, 0.5), fv in [-0.5, 0.5)
    fu = (np.arange(p, dtype=np.float64) - p / 2.0) / float(p)
    fv = (np.arange(q, dtype=np.float64) - q / 2.0) / float(q)
    fvv, fuu = np.meshgrid(fv, fu)
    f2 = fuu**2 + fvv**2

    h_log = -4.0 * (np.pi**2) * f2 * np.exp(-2.0 * (np.pi**2) * (sigma**2) * f2)
    spec_filtered = spec_shifted * h_log
    spatial_full = np.real(ifft2d(ifftshift(spec_filtered)))
    response = spatial_full[r0:r1, c0:c1]
    edges = zero_crossing_edges(response, threshold_ratio=zero_cross_thresh_ratio)

    return {
        "edges": edges,
        "magnitude": np.abs(response),
        "response": response,
        "filter_mask": np.abs(h_log),
        "spectrum_orig_log": log_magnitude_spectrum(spec_shifted),
        "spectrum_filt_log": log_magnitude_spectrum(spec_filtered),
        "sigma": sigma,
    }


def fourier_notch_then_edge(
    image: np.ndarray,
    sigma_log: float = 1.4,
    notch_radius: float = 8.0,
    notch_order: int = 2,
    zero_cross_thresh_ratio: float = 0.12,
    manual_peaks: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Kết hợp lọc chặn dải (Notch Reject) khử nhiễu tuần hoàn và LoG phát hiện biên
    trong cùng một bước nhân phổ duy nhất của miền Fourier.

    Giữ nguyên kích thước luỹ thừa của 2 để sóng sin tuần hoàn hội tụ thành các đỉnh xung sắc nét.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    p = next_power_of_two(h)
    q = next_power_of_two(w)
    if p == h and q == w:
        padded = img
        r0, r1, c0, c1 = 0, h, 0, w
    else:
        pad_top = (p - h) // 2
        pad_bottom = p - h - pad_top
        pad_left = (q - w) // 2
        pad_right = q - w - pad_left
        padded = pad_image(img, pad_top, pad_bottom, pad_left, pad_right, mode="reflect")
        r0, r1, c0, c1 = pad_top, pad_top + h, pad_left, pad_left + w

    spec_shifted = fftshift(fft2d(padded))
    peaks = manual_peaks if manual_peaks is not None else detect_periodic_noise_peaks(spec_shifted)
    h_notch = notch_reject_mask(p, q, peaks, radius=notch_radius, order=notch_order)

    # Ảnh đã khử nhiễu tuần hoàn (để trực quan hoá bước trung gian)
    spec_denoised = spec_shifted * h_notch
    denoised_image = np.clip(np.real(ifft2d(ifftshift(spec_denoised)))[r0:r1, c0:c1], 0.0, 255.0)

    # Nhân tiếp với hàm truyền LoG tần số để phát hiện biên
    fu = (np.arange(p, dtype=np.float64) - p / 2.0) / float(p)
    fv = (np.arange(q, dtype=np.float64) - q / 2.0) / float(q)
    fvv, fuu = np.meshgrid(fv, fu)
    f2 = fuu**2 + fvv**2
    h_log = -4.0 * (np.pi**2) * f2 * np.exp(-2.0 * (np.pi**2) * (sigma_log**2) * f2)

    spec_final = spec_denoised * h_log
    response = np.real(ifft2d(ifftshift(spec_final)))[r0:r1, c0:c1]
    edges = zero_crossing_edges(response, threshold_ratio=zero_cross_thresh_ratio)

    return {
        "edges": edges,
        "denoised_image": denoised_image,
        "magnitude": np.abs(response),
        "response": response,
        "detected_peaks": peaks,
        "notch_mask": h_notch,
        "spectrum_orig_log": log_magnitude_spectrum(spec_shifted),
        "spectrum_denoised_log": log_magnitude_spectrum(spec_denoised),
    }
