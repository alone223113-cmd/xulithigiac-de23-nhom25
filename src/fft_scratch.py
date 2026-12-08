"""Tự cài đặt Biến đổi Fourier Nhanh 1D & 2D (Cooley-Tukey Radix-2 Iterative FFT)
hoàn toàn bằng NumPy thuần — KHÔNG sử dụng numpy.fft, scipy.fft hay cv2.dft.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# Bộ nhớ đệm chỉ số đảo bit và hệ số xoay (twiddle factors) theo kích thước N
_BIT_REV_CACHE: Dict[int, np.ndarray] = {}
_TWIDDLE_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def is_power_of_two(n: int) -> bool:
    """Kiểm tra số nguyên dương n có phải luỹ thừa của 2 hay không."""
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Trả về luỹ thừa của 2 nhỏ nhất >= n."""
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


def _get_bit_reversal_indices(n: int) -> np.ndarray:
    """Tính mảng hoán vị đảo bit cho thuật toán Cooley-Tukey Radix-2."""
    if n in _BIT_REV_CACHE:
        return _BIT_REV_CACHE[n]
    bits = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for _ in range(bits):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    _BIT_REV_CACHE[n] = rev
    return rev


def _get_twiddle_factors(size: int, sign: int) -> np.ndarray:
    """Tính hệ số xoay W_size^k = exp(sign * j * 2*pi * k / size) với k = 0 .. size/2 - 1."""
    key = (size, sign)
    if key in _TWIDDLE_CACHE:
        return _TWIDDLE_CACHE[key]
    half = size // 2
    k = np.arange(half, dtype=np.float64)
    w = np.exp((sign * 2j * np.pi / float(size)) * k)
    _TWIDDLE_CACHE[key] = w
    return w


def _fft1d_batch(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """FFT/IFFT 1D theo từng hàng trên mảng 2D shape (batch, N) với N = 2^m."""
    arr = np.asarray(x, dtype=np.complex128)
    batch, n = arr.shape
    if not is_power_of_two(n):
        raise ValueError(f"Độ dài FFT Radix-2 phải là luỹ thừa của 2, nhận được N={n}")
    if n == 1:
        return arr.copy()

    # Bước 1: Hoán vị đảo bit
    bit_rev = _get_bit_reversal_indices(n)
    out = arr[:, bit_rev].copy()

    # Bước 2: Các tầng bướm (butterfly stages) lặp từ size = 2 đến N
    sign = 1 if inverse else -1
    size = 2
    while size <= n:
        half = size // 2
        twiddle = _get_twiddle_factors(size, sign)  # shape (half,)
        view = out.reshape(batch, n // size, size)
        even = view[:, :, :half].copy()
        odd = view[:, :, half:] * twiddle
        view[:, :, :half] = even + odd
        view[:, :, half:] = even - odd
        size <<= 1

    if inverse:
        out /= float(n)
    return out


def fft1d(x: np.ndarray) -> np.ndarray:
    """Biến đổi Fourier nhanh 1D tự cài đặt (Radix-2)."""
    arr = np.asarray(x, dtype=np.complex128)
    if arr.ndim != 1:
        raise ValueError("fft1d yêu cầu mảng 1 chiều.")
    return _fft1d_batch(arr[None, :], inverse=False)[0]


def ifft1d(x: np.ndarray) -> np.ndarray:
    """Biến đổi Fourier ngược nhanh 1D tự cài đặt (Radix-2)."""
    arr = np.asarray(x, dtype=np.complex128)
    if arr.ndim != 1:
        raise ValueError("ifft1d yêu cầu mảng 1 chiều.")
    return _fft1d_batch(arr[None, :], inverse=True)[0]


def fft2d(image: np.ndarray) -> np.ndarray:
    """Biến đổi Fourier nhanh 2D theo tính chất khả tách: FFT theo hàng -> FFT theo cột.

    Kích thước ảnh đầu vào (P, Q) phải là luỹ thừa của 2.
    """
    arr = np.asarray(image, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError("fft2d yêu cầu mảng 2 chiều.")
    rows_fft = _fft1d_batch(arr, inverse=False)
    cols_fft = _fft1d_batch(rows_fft.T, inverse=False).T
    return cols_fft


def ifft2d(spectrum: np.ndarray) -> np.ndarray:
    """Biến đổi Fourier ngược nhanh 2D: IFFT theo hàng -> IFFT theo cột."""
    arr = np.asarray(spectrum, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError("ifft2d yêu cầu mảng 2 chiều.")
    rows_ifft = _fft1d_batch(arr, inverse=True)
    cols_ifft = _fft1d_batch(rows_ifft.T, inverse=True).T
    return cols_ifft


def fftshift(arr: np.ndarray) -> np.ndarray:
    """Dịch thành phần tần số 0 (DC) từ góc trên-trái vào tâm mảng 2D."""
    a = np.asarray(arr)
    if a.ndim == 1:
        mid = (a.shape[0] + 1) // 2
        return np.concatenate([a[mid:], a[:mid]], axis=0)
    if a.ndim == 2:
        r_mid = (a.shape[0] + 1) // 2
        c_mid = (a.shape[1] + 1) // 2
        shifted_r = np.concatenate([a[r_mid:, :], a[:r_mid, :]], axis=0)
        return np.concatenate([shifted_r[:, c_mid:], shifted_r[:, :c_mid]], axis=1)
    raise ValueError("fftshift chỉ hỗ trợ mảng 1D hoặc 2D.")


def ifftshift(arr: np.ndarray) -> np.ndarray:
    """Nghịch đảo của fftshift: đưa tần số 0 (DC) từ tâm về lại góc trên-trái."""
    a = np.asarray(arr)
    if a.ndim == 1:
        mid = a.shape[0] // 2
        return np.concatenate([a[mid:], a[:mid]], axis=0)
    if a.ndim == 2:
        r_mid = a.shape[0] // 2
        c_mid = a.shape[1] // 2
        shifted_r = np.concatenate([a[r_mid:, :], a[:r_mid, :]], axis=0)
        return np.concatenate([shifted_r[:, c_mid:], shifted_r[:, :c_mid]], axis=1)
    raise ValueError("ifftshift chỉ hỗ trợ mảng 1D hoặc 2D.")


def log_magnitude_spectrum(spectrum_shifted: np.ndarray) -> np.ndarray:
    """Tính phổ biên độ logarit log(1 + |F(u, v)|) để trực quan hoá."""
    return np.log1p(np.abs(spectrum_shifted))
