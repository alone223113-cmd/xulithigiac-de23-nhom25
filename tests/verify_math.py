"""Kiểm chứng toán học cho toàn bộ thuật toán tự cài đặt từ đầu (Đề 23).

Kiểm tra:
1. Cooley-Tukey FFT 1D/2D khớp định nghĩa DFT trực tiếp, bảo toàn năng lượng Parseval và nghịch đảo chính xác.
2. Định lý tích chập: convolve2d (miền không gian) == convolve2d_fft (miền Fourier) với sai số < 1e-11.
3. Tương đương Sobel không gian vs Sobel Fourier.
4. Biến đổi khoảng cách Euclid chính xác (EDT) khớp vét cạn brute-force.
5. Kiểm tra tĩnh đảm bảo thư mục src/ không gọi hàm xử lý ảnh/FFT có sẵn (cv2, scipy, skimage, np.fft).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core_ops import convolve2d, gaussian_kernel_2d, log_kernel_2d
from src.fft_scratch import fft1d, fft2d, fftshift, ifft1d, ifft2d, ifftshift
from src.fourier import convolve2d_fft, fourier_sobel_edge
from src.metrics import exact_euclidean_distance_transform
from src.spatial import sobel_edge


def _direct_dft_1d(x: np.ndarray) -> np.ndarray:
    """Định nghĩa DFT 1D trực tiếp O(N^2) dùng làm chuẩn đối chiếu toán học."""
    n = x.shape[0]
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    w = np.exp(-2j * np.pi * k * m / float(n))
    return np.sum(w * x[None, :], axis=1)


def test_fft_correctness() -> None:
    rng = np.random.default_rng(123)

    # 1. Đối chiếu FFT 1D với định nghĩa DFT trực tiếp
    x1 = rng.normal(size=64) + 1j * rng.normal(size=64)
    y_fft = fft1d(x1)
    y_dft = _direct_dft_1d(x1)
    err_1d = float(np.max(np.abs(y_fft - y_dft)))
    assert err_1d < 1e-11, f"FFT 1D sai lệch quá lớn: {err_1d}"

    # 2. Nghịch đảo 1D
    x1_rec = ifft1d(y_fft)
    err_rec1 = float(np.max(np.abs(x1 - x1_rec)))
    assert err_rec1 < 1e-12, f"IFFT 1D sai lệch quá lớn: {err_rec1}"

    # 3. FFT 2D: nghịch đảo, Parseval và fftshift/ifftshift
    img = rng.uniform(0.0, 255.0, size=(64, 128))
    spec = fft2d(img)
    rec = np.real(ifft2d(spec))
    err_rec2 = float(np.max(np.abs(img - rec)))
    assert err_rec2 < 1e-11, f"IFFT 2D sai lệch quá lớn: {err_rec2}"

    energy_spatial = float(np.sum(np.abs(img) ** 2))
    energy_freq = float(np.sum(np.abs(spec) ** 2)) / float(img.size)
    rel_parseval = abs(energy_spatial - energy_freq) / energy_spatial
    assert rel_parseval < 1e-12, f"Vi phạm định lý Parseval: {rel_parseval}"

    shifted = fftshift(spec)
    unshifted = ifftshift(shifted)
    assert float(np.max(np.abs(spec - unshifted))) == 0.0, "fftshift/ifftshift không khớp nghịch đảo!"

    print(
        f"[PASS] FFT 1D/2D: max_err_vs_DFT={err_1d:.2e}, roundtrip_2D={err_rec2:.2e}, "
        f"Parseval_rel_err={rel_parseval:.2e}"
    )


def test_convolution_theorem() -> None:
    rng = np.random.default_rng(7)
    img = rng.uniform(0.0, 255.0, size=(64, 64))
    ker_g = gaussian_kernel_2d(9, sigma=1.8)
    ker_log = log_kernel_2d(11, sigma=1.6)

    for name, ker in (("Gaussian 9x9", ker_g), ("LoG 11x11", ker_log)):
        for mode in ("zero", "reflect"):
            s_out = convolve2d(img, ker, mode=mode)
            f_out = convolve2d_fft(img, ker, mode=mode)
            mae = float(np.mean(np.abs(s_out - f_out)))
            max_err = float(np.max(np.abs(s_out - f_out)))
            assert max_err < 1e-10, f"Định lý tích chập sai lệch ({name}, {mode}): max_err={max_err}"
            print(f"[PASS] Định lý tích chập ({name}, mode={mode}): MAE={mae:.2e}, MaxErr={max_err:.2e}")

    # Tương đương Sobel không gian vs Sobel Fourier
    s_sobel = sobel_edge(img, apply_nms=False)
    f_sobel = fourier_sobel_edge(img, apply_nms=False)
    sobel_diff = float(np.max(np.abs(s_sobel["magnitude"] - f_sobel["magnitude"])))
    assert sobel_diff < 1e-10, f"Sobel không gian và Fourier lệch nhau: {sobel_diff}"
    print(f"[PASS] Sobel Không gian vs Sobel Fourier: MaxErr={sobel_diff:.2e}")


def test_exact_edt() -> None:
    rng = np.random.default_rng(99)
    mask = (rng.random((40, 48)) < 0.08).astype(np.uint8)
    mask[0, 0] = 1  # đảm bảo khác rỗng

    edt_fast = exact_euclidean_distance_transform(mask)

    # Đối chiếu bằng vét cạn khoảng cách Euclid
    pts_y, pts_x = np.nonzero(mask)
    yy, xx = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    dist_sq = np.min((yy[:, :, None] - pts_y[None, None, :]) ** 2 + (xx[:, :, None] - pts_x[None, None, :]) ** 2, axis=2)
    edt_brute = np.sqrt(dist_sq)

    err = float(np.max(np.abs(edt_fast - edt_brute)))
    assert err < 1e-12, f"EDT chính xác bị lệch: {err}"
    print(f"[PASS] Exact EDT O(H*W) vs Brute-force: MaxErr={err:.2e}")


def test_no_builtin_image_or_fft_libs() -> None:
    forbidden_modules = {"cv2", "scipy", "skimage"}
    src_dir = ROOT / "src"
    for py_file in sorted(src_dir.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_modules, f"Cấm import {alias.name} trong {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_modules, f"Cấm import từ {node.module} trong {py_file.name}"
            elif isinstance(node, ast.Attribute) and node.attr == "fft":
                # Đảm bảo không gọi np.fft / numpy.fft
                if isinstance(node.value, ast.Name) and node.value.id in {"np", "numpy"}:
                    raise AssertionError(f"Phát hiện gọi {node.value.id}.fft trong {py_file.name}!")
    print("[PASS] Kiểm tra tĩnh src/: 0 lời gọi cv2 / scipy / skimage / np.fft (100% tự cài đặt).")


def main() -> None:
    print("=== BẮT ĐẦU KIỂM CHỨNG TOÁN HỌC & TỰ CÀI ĐẶT (ĐỀ 23) ===")
    test_no_builtin_image_or_fft_libs()
    test_fft_correctness()
    test_convolution_theorem()
    test_exact_edt()
    print("=== TẤT CẢ KIỂM CHỨNG ĐỀU ĐẠT 100% ===")


if __name__ == "__main__":
    main()
