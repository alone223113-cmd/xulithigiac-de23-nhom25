"""Chạy toàn bộ 4 thí nghiệm so sánh phát hiện biên Miền Không gian vs Miền Fourier (Đề 23).

Xuất toàn bộ bảng số liệu (.csv) và hình ảnh minh hoạ chất lượng cao (.png) vào thư mục `results/`.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core_ops import convolve2d, gaussian_kernel_2d
from src.datasets import (
    TestImage,
    add_gaussian_noise,
    add_periodic_noise,
    add_salt_pepper_noise,
    build_default_dataset,
    make_geometric_shapes,
)
from src.fourier import (
    convolve2d_fft,
    fourier_bandpass_edge,
    fourier_hpf_edge,
    fourier_log_edge,
    fourier_notch_then_edge,
    fourier_sobel_edge,
)
from src.metrics import benchmark_function, evaluate_edge_map, psnr
from src.spatial import (
    canny_edge,
    laplacian_edge,
    log_edge,
    prewitt_edge,
    scharr_edge,
    sobel_edge,
)
from src.visualize import (
    plot_clean_comparison_grid,
    plot_dataset_overview,
    plot_fourier_ringing_analysis,
    plot_noise_robustness_curves,
    plot_noise_visual_comparison,
    plot_parameter_sensitivity,
    plot_periodic_noise_showcase,
    plot_runtime_scaling,
)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_experiment_1_clean(dataset: List[TestImage], results_dir: Path) -> None:
    """Thí nghiệm 1: So sánh độ chính xác biên trên bộ ảnh sạch (cả ảnh tổng hợp có GT & ảnh cảnh)."""
    print("\n[Thí nghiệm 1] Đang đánh giá trên bộ ảnh sạch...")
    methods_spatial: List[Tuple[str, Callable[[np.ndarray], Dict[str, Any]]]] = [
        ("Sobel", lambda im: sobel_edge(im, apply_nms=True)),
        ("Prewitt", lambda im: prewitt_edge(im, apply_nms=True)),
        ("Scharr", lambda im: scharr_edge(im, apply_nms=True)),
        ("Laplacian", lambda im: laplacian_edge(im, use_8_neighbor=True)),
        ("LoG (σ=1.4)", lambda im: log_edge(im, sigma=1.4)),
        ("Canny (σ=1.4)", lambda im: canny_edge(im, sigma=1.4)),
    ]
    methods_fourier: List[Tuple[str, Callable[[np.ndarray], Dict[str, Any]]]] = [
        ("Ideal HPF", lambda im: fourier_hpf_edge(im, filter_type="ideal", d0=35.0)),
        ("Butterworth HPF", lambda im: fourier_hpf_edge(im, filter_type="butterworth", d0=35.0, order=2)),
        ("Gaussian HPF", lambda im: fourier_hpf_edge(im, filter_type="gaussian", d0=35.0)),
        ("Band-Pass HPF", lambda im: fourier_bandpass_edge(im, d_low=28.0, d_high=110.0)),
        ("Freq-Sobel", lambda im: fourier_sobel_edge(im, apply_nms=True)),
        ("Freq-LoG (σ=1.4)", lambda im: fourier_log_edge(im, sigma=1.4)),
    ]

    csv_rows: List[Dict[str, Any]] = []

    for item in dataset:
        spatial_vis: List[Tuple[str, np.ndarray, str]] = []
        fourier_vis: List[Tuple[str, np.ndarray, str]] = []

        for domain, m_list, vis_bucket in (
            ("Spatial", methods_spatial, spatial_vis),
            ("Fourier", methods_fourier, fourier_vis),
        ):
            for name, fn in m_list:
                res = fn(item.image)
                edges = res["edges"]
                if item.ground_truth is not None:
                    m = evaluate_edge_map(edges, item.ground_truth, tolerance=1.0)
                    csv_rows.append(
                        {
                            "image": item.name,
                            "domain": domain,
                            "method": name,
                            "precision_tol1": round(m["precision_tol1"], 4),
                            "recall_tol1": round(m["recall_tol1"], 4),
                            "f1_tol1": round(m["f1_tol1"], 4),
                            "f1_exact": round(m["f1_exact"], 4),
                            "iou_exact": round(m["iou_exact"], 4),
                            "pfom": round(m["pfom"], 4),
                            "edge_pixels": int(m["edge_pixels"]),
                            "gt_pixels": int(m["gt_pixels"]),
                        }
                    )
                    sub = f"F1={m['f1_tol1']:.3f} | PFOM={m['pfom']:.3f}"
                else:
                    sub = f"Biên: {int(edges.sum())} px ({100.0 * edges.mean():.1f}%)"
                vis_bucket.append((name, edges, sub))

        if item.name == "geometric_shapes":
            plot_clean_comparison_grid(
                title="So sánh phát hiện biên trên ảnh Hình học tổng hợp (Có Ground Truth)",
                image=item.image,
                ground_truth=item.ground_truth,
                spatial_results=spatial_vis,
                fourier_results=fourier_vis,
                out_path=results_dir / "fig2a_clean_geometric.png",
            )
        elif item.name == "architecture_scene":
            plot_clean_comparison_grid(
                title="So sánh phát hiện biên trên ảnh Cảnh kiến trúc (Chi tiết cạnh thẳng & cửa sổ)",
                image=item.image,
                ground_truth=None,
                spatial_results=spatial_vis,
                fourier_results=fourier_vis,
                out_path=results_dir / "fig2b_clean_architecture.png",
            )
        elif item.category == "custom":
            plot_clean_comparison_grid(
                title=f"So sánh phát hiện biên trên ảnh chụp thực tế: {item.title}",
                image=item.image,
                ground_truth=None,
                spatial_results=spatial_vis,
                fourier_results=fourier_vis,
                out_path=results_dir / f"fig2c_{item.name}.png",
            )

    write_csv(csv_rows, results_dir / "exp1_clean_metrics.csv")
    print(f"  -> Đã lưu bảng exp1_clean_metrics.csv ({len(csv_rows)} dòng) và biểu đồ fig2a, fig2b.")


def run_experiment_2_ringing_and_params(geo: TestImage, results_dir: Path) -> None:
    """Thí nghiệm 2: Phân tích phổ Fourier, hiệu ứng Ringing (Gibbs) và độ nhạy tham số D0, bậc n."""
    print("\n[Thí nghiệm 2] Đang phân tích hiệu ứng Ringing và khảo sát tham số miền Fourier...")
    assert geo.ground_truth is not None

    ihpf = fourier_hpf_edge(geo.image, filter_type="ideal", d0=35.0)
    bhpf = fourier_hpf_edge(geo.image, filter_type="butterworth", d0=35.0, order=2)
    ghpf = fourier_hpf_edge(geo.image, filter_type="gaussian", d0=35.0)

    # Chọn dòng cắt ngang qua hình chữ nhật và hình tròn (y ≈ 0.26 * H)
    profile_row = int(0.26 * geo.image.shape[0])
    plot_fourier_ringing_analysis(
        image=geo.image,
        ihpf_res=ihpf,
        bhpf_res=bhpf,
        ghpf_res=ghpf,
        profile_row=profile_row,
        out_path=results_dir / "fig3_fourier_spectra_and_ringing.png",
    )

    # Khảo sát D0 (Gaussian HPF) và bậc lọc n (Butterworth HPF)
    rows: List[Dict[str, Any]] = []
    d0_panels: List[Tuple[str, np.ndarray, str]] = []
    for d0 in (12.0, 25.0, 45.0, 75.0):
        res = fourier_hpf_edge(geo.image, filter_type="gaussian", d0=d0)
        m = evaluate_edge_map(res["edges"], geo.ground_truth, tolerance=1.0)
        rows.append(
            {
                "sweep": "GHPF_D0",
                "d0": d0,
                "order": "-",
                "f1_tol1": round(m["f1_tol1"], 4),
                "pfom": round(m["pfom"], 4),
                "edge_pixels": int(m["edge_pixels"]),
            }
        )
        d0_panels.append((f"GHPF (D0 = {int(d0)})", res["edges"], f"F1={m['f1_tol1']:.3f} | PFOM={m['pfom']:.3f}"))

    order_panels: List[Tuple[str, np.ndarray, str]] = []
    for order in (1, 2, 5, 15):
        res = fourier_hpf_edge(geo.image, filter_type="butterworth", d0=35.0, order=order)
        m = evaluate_edge_map(res["edges"], geo.ground_truth, tolerance=1.0)
        rows.append(
            {
                "sweep": "BHPF_order",
                "d0": 35.0,
                "order": order,
                "f1_tol1": round(m["f1_tol1"], 4),
                "pfom": round(m["pfom"], 4),
                "edge_pixels": int(m["edge_pixels"]),
            }
        )
        order_panels.append((f"BHPF (D0=35, n={order})", res["edges"], f"F1={m['f1_tol1']:.3f} | PFOM={m['pfom']:.3f}"))

    write_csv(rows, results_dir / "exp2_parameter_sweep.csv")
    plot_parameter_sensitivity(d0_panels, order_panels, results_dir / "fig4_parameter_sensitivity.png")
    print("  -> Đã lưu exp2_parameter_sweep.csv và fig3, fig4.")


def run_experiment_3_noise(geo: TestImage, results_dir: Path) -> None:
    """Thí nghiệm 3: Đánh giá độ bền kháng nhiễu Gaussian, Salt & Pepper, và ưu thế Fourier với nhiễu tuần hoàn."""
    print("\n[Thí nghiệm 3] Đang chạy kịch bản kiểm thử nhiễu (Gaussian, Salt & Pepper, Periodic)...")
    assert geo.ground_truth is not None

    detectors: List[Tuple[str, str, Callable[[np.ndarray], Dict[str, Any]]]] = [
        ("Spatial", "Spatial Sobel", lambda im: sobel_edge(im, apply_nms=True)),
        ("Spatial", "Spatial LoG", lambda im: log_edge(im, sigma=1.6)),
        ("Spatial", "Spatial Canny", lambda im: canny_edge(im, sigma=1.6)),
        ("Fourier", "Fourier IHPF", lambda im: fourier_hpf_edge(im, filter_type="ideal", d0=35.0)),
        ("Fourier", "Fourier GHPF", lambda im: fourier_hpf_edge(im, filter_type="gaussian", d0=35.0)),
        ("Fourier", "Fourier Band-Pass", lambda im: fourier_bandpass_edge(im, d_low=25.0, d_high=75.0)),
        ("Fourier", "Fourier LoG", lambda im: fourier_log_edge(im, sigma=1.6)),
    ]

    sigmas = [0.0, 10.0, 20.0, 35.0, 50.0]
    f1_curves: Dict[str, List[float]] = {name: [] for _, name, _ in detectors}
    pfom_curves: Dict[str, List[float]] = {name: [] for _, name, _ in detectors}
    noise_rows: List[Dict[str, Any]] = []

    visual_sigma = 25.0
    noisy_vis_img = add_gaussian_noise(geo.image, sigma=visual_sigma, seed=42)
    noisy_vis_psnr = psnr(geo.image, noisy_vis_img)
    vis_panels: List[Tuple[str, np.ndarray, str]] = []

    for sigma in sigmas:
        noisy = add_gaussian_noise(geo.image, sigma=sigma, seed=42)
        cur_psnr = psnr(geo.image, noisy)
        for domain, name, fn in detectors:
            res = fn(noisy)
            m = evaluate_edge_map(res["edges"], geo.ground_truth, tolerance=1.0)
            f1_curves[name].append(m["f1_tol1"])
            pfom_curves[name].append(m["pfom"])
            noise_rows.append(
                {
                    "noise_type": "gaussian",
                    "level": sigma,
                    "psnr_db": round(cur_psnr, 2) if np.isfinite(cur_psnr) else "inf",
                    "domain": domain,
                    "method": name,
                    "precision_tol1": round(m["precision_tol1"], 4),
                    "recall_tol1": round(m["recall_tol1"], 4),
                    "f1_tol1": round(m["f1_tol1"], 4),
                    "pfom": round(m["pfom"], 4),
                }
            )

    # Hình minh hoạ trực quan tại sigma = 25
    for _, name, fn in detectors:
        res = fn(noisy_vis_img)
        m = evaluate_edge_map(res["edges"], geo.ground_truth, tolerance=1.0)
        vis_panels.append((name, res["edges"], f"F1={m['f1_tol1']:.3f} | PFOM={m['pfom']:.3f}"))

    plot_noise_visual_comparison(
        noisy_img=noisy_vis_img,
        sigma=visual_sigma,
        psnr_val=noisy_vis_psnr,
        panels=vis_panels,
        out_path=results_dir / "fig5_noise_gaussian_visual.png",
    )
    plot_noise_robustness_curves(
        sigmas=sigmas,
        f1_by_method=f1_curves,
        pfom_by_method=pfom_curves,
        out_path=results_dir / "fig6_noise_robustness_curves.png",
    )

    # Thêm đánh giá nhiễu Salt & Pepper (mật độ 4%)
    sp_img = add_salt_pepper_noise(geo.image, amount=0.04, seed=42)
    sp_psnr = psnr(geo.image, sp_img)
    for domain, name, fn in detectors:
        res = fn(sp_img)
        m = evaluate_edge_map(res["edges"], geo.ground_truth, tolerance=1.0)
        noise_rows.append(
            {
                "noise_type": "salt_pepper",
                "level": 0.04,
                "psnr_db": round(sp_psnr, 2),
                "domain": domain,
                "method": name,
                "precision_tol1": round(m["precision_tol1"], 4),
                "recall_tol1": round(m["recall_tol1"], 4),
                "f1_tol1": round(m["f1_tol1"], 4),
                "pfom": round(m["pfom"], 4),
            }
        )

    write_csv(noise_rows, results_dir / "exp3_noise_metrics.csv")

    # Kịch bản đặc thù: Nhiễu tuần hoàn cường độ mạnh (Sinusoidal Periodic Noise)
    # Dịch nhẹ biên độ nền vào [55, 200] để sóng sin không bị bão hoà phi tuyến tại 0/255
    geo_mid = 55.0 + (geo.image / 255.0) * 145.0
    periodic_img = add_periodic_noise(geo_mid, amplitude=75.0, freq_pairs=((26.0, 20.0), (-22.0, 30.0)))
    periodic_psnr = psnr(geo_mid, periodic_img)

    p_sobel = sobel_edge(periodic_img, apply_nms=True)
    p_canny = canny_edge(periodic_img, sigma=1.4)
    p_log = log_edge(periodic_img, sigma=1.4)
    p_ghpf = fourier_hpf_edge(periodic_img, filter_type="gaussian", d0=35.0)
    p_notch = fourier_notch_then_edge(periodic_img, sigma_log=1.4, notch_radius=9.0, zero_cross_thresh_ratio=0.14)

    periodic_rows = []
    for domain, name, res in (
        ("Spatial", "Spatial Sobel", p_sobel),
        ("Spatial", "Spatial LoG", p_log),
        ("Spatial", "Spatial Canny", p_canny),
        ("Fourier", "Fourier GHPF (không Notch)", p_ghpf),
        ("Fourier", "Fourier Notch + Freq-LoG", p_notch),
    ):
        m = evaluate_edge_map(res["edges"], geo.ground_truth, tolerance=1.0)
        periodic_rows.append(
            {
                "psnr_db": round(periodic_psnr, 2),
                "domain": domain,
                "method": name,
                "precision_tol1": round(m["precision_tol1"], 4),
                "recall_tol1": round(m["recall_tol1"], 4),
                "f1_tol1": round(m["f1_tol1"], 4),
                "pfom": round(m["pfom"], 4),
                "detected_peak_pairs": len(p_notch["detected_peaks"]) if "Notch" in name else "-",
            }
        )
    write_csv(periodic_rows, results_dir / "exp3_periodic_noise_metrics.csv")

    m_sobel = evaluate_edge_map(p_sobel["edges"], geo.ground_truth, tolerance=1.0)
    m_canny = evaluate_edge_map(p_canny["edges"], geo.ground_truth, tolerance=1.0)
    m_notch = evaluate_edge_map(p_notch["edges"], geo.ground_truth, tolerance=1.0)
    plot_periodic_noise_showcase(
        noisy_img=periodic_img,
        sobel_edges=p_sobel["edges"],
        sobel_sub=f"F1={m_sobel['f1_tol1']:.3f} | PFOM={m_sobel['pfom']:.3f}",
        canny_edges=p_canny["edges"],
        canny_sub=f"F1={m_canny['f1_tol1']:.3f} | PFOM={m_canny['pfom']:.3f}",
        notch_res=p_notch,
        notch_sub=f"F1={m_notch['f1_tol1']:.3f} | PFOM={m_notch['pfom']:.3f}",
        out_path=results_dir / "fig7_periodic_noise_advantage.png",
    )
    print("  -> Đã lưu exp3_noise_metrics.csv, exp3_periodic_noise_metrics.csv và fig5, fig6, fig7.")


def run_experiment_4_runtime(results_dir: Path) -> None:
    """Thí nghiệm 4: Đo hiệu năng tính toán theo kích thước kernel KxK và kích thước ảnh NxN."""
    print("\n[Thí nghiệm 4] Đang đo hiệu năng tính toán (Runtime Scaling)...")
    base_img = make_geometric_shapes(size=256).image

    # A. Tăng kích thước kernel trên cùng ảnh 256x256
    kernel_sizes = [3, 5, 9, 15, 21, 31, 41]
    spatial_k_ms: List[float] = []
    fft_k_ms: List[float] = []
    k_rows: List[Dict[str, Any]] = []

    for k in kernel_sizes:
        ker = gaussian_kernel_2d(k, sigma=max(1.0, k / 6.0))
        s_mean, s_std = benchmark_function(lambda: convolve2d(base_img, ker, mode="zero"), runs=4, warmup=1)
        f_mean, f_std = benchmark_function(lambda: convolve2d_fft(base_img, ker, mode="zero"), runs=4, warmup=1)
        spatial_k_ms.append(s_mean)
        fft_k_ms.append(f_mean)
        k_rows.append(
            {
                "image_size": "256x256",
                "kernel_size": f"{k}x{k}",
                "spatial_mean_ms": round(s_mean, 2),
                "spatial_std_ms": round(s_std, 2),
                "fft_mean_ms": round(f_mean, 2),
                "fft_std_ms": round(f_std, 2),
                "speedup_fft_vs_spatial": round(s_mean / max(f_mean, 1e-6), 2),
            }
        )
    write_csv(k_rows, results_dir / "exp4_runtime_kernel_scaling.csv")

    # B. Tăng kích thước ảnh với các thuật toán hoàn chỉnh
    image_sizes = [64, 128, 256, 512]
    algo_specs: List[Tuple[str, Callable[[np.ndarray], object]]] = [
        ("Spatial Sobel (3×3)", lambda im: sobel_edge(im, apply_nms=True)),
        ("Spatial LoG (9×9)", lambda im: log_edge(im, sigma=1.4, kernel_size=9)),
        ("Spatial Canny", lambda im: canny_edge(im, sigma=1.4)),
        ("Fourier GHPF", lambda im: fourier_hpf_edge(im, filter_type="gaussian", d0=35.0)),
        ("Fourier LoG", lambda im: fourier_log_edge(im, sigma=1.4)),
    ]
    runtime_by_algo: Dict[str, List[float]] = {name: [] for name, _ in algo_specs}
    img_rows: List[Dict[str, Any]] = []

    for sz in image_sizes:
        im = make_geometric_shapes(size=sz).image
        runs = 5 if sz <= 256 else 3
        for name, fn in algo_specs:
            mean_ms, std_ms = benchmark_function(lambda: fn(im), runs=runs, warmup=1)
            runtime_by_algo[name].append(mean_ms)
            img_rows.append(
                {
                    "image_size": f"{sz}x{sz}",
                    "algorithm": name,
                    "mean_ms": round(mean_ms, 2),
                    "std_ms": round(std_ms, 2),
                }
            )
    write_csv(img_rows, results_dir / "exp4_runtime_image_scaling.csv")

    plot_runtime_scaling(
        kernel_sizes=kernel_sizes,
        spatial_k_ms=spatial_k_ms,
        fft_k_ms=fft_k_ms,
        image_sizes=image_sizes,
        runtime_by_algo=runtime_by_algo,
        out_path=results_dir / "fig8_runtime_scaling.png",
    )
    print("  -> Đã lưu exp4_runtime_kernel_scaling.csv, exp4_runtime_image_scaling.csv và fig8.")


def main() -> None:
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== KHỞI TẠO BỘ DỮ LIỆU & CHẠY THỰC NGHIỆM ĐỀ 23 ===")
    dataset = build_default_dataset(data_dir=data_dir, size=256)
    plot_dataset_overview(dataset, results_dir / "fig1_dataset_overview.png")
    print(f"Đã tạo/nạp {len(dataset)} ảnh kiểm thử trong {data_dir} và xuất fig1_dataset_overview.png.")

    geo = dataset[0]  # geometric_shapes có ground truth chính xác
    run_experiment_1_clean(dataset, results_dir)
    run_experiment_2_ringing_and_params(geo, results_dir)
    run_experiment_3_noise(geo, results_dir)
    run_experiment_4_runtime(results_dir)

    print("\n=== HOÀN TẤT TOÀN BỘ THỰC NGHIỆM! ===")
    print(f"Toàn bộ bảng số liệu CSV và hình ảnh biểu đồ đã được lưu tại: {results_dir}")


if __name__ == "__main__":
    main()
