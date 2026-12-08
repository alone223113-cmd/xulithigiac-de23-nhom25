"""Demo tương tác & dòng lệnh chạy trực tiếp Đề 23 trên BẤT KỲ ảnh nào từ máy tính.

Hỗ trợ cả 2 chế độ:
1. Chế độ giao diện (GUI - mặc định khi chạy `python3 demo.py` không kèm đường dẫn):
   Mở cửa sổ chọn ảnh bất kỳ từ máy tính (Finder/Explorer), chỉnh D0, bậc n, sigma,
   tuỳ chọn thử nhiễu và xem ngay so sánh Miền Không gian vs Miền Fourier.
2. Chế độ dòng lệnh (CLI):
   python3 demo.py /duong/dan/toi/anh_bat_ky.jpg
   python3 demo.py --image ~/Desktop/anh.png --d0 35 --order 2 --sigma 1.4 --out ket_qua.png

Toàn bộ thuật toán phát hiện biên và FFT 2D chạy từ mã nguồn tự cài đặt trong `src/`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core_ops import to_grayscale
from src.datasets import add_gaussian_noise, add_periodic_noise
from src.fourier import (
    fourier_hpf_edge,
    fourier_log_edge,
    fourier_notch_then_edge,
    fourier_sobel_edge,
)
from src.spatial import canny_edge, laplacian_edge, log_edge, prewitt_edge, sobel_edge

plt.rcParams["font.family"] = "DejaVu Sans"


def load_arbitrary_image(image_path: Path, max_side: int = 320) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Đọc ảnh bất kỳ từ ổ cứng, giữ nguyên tỷ lệ khung hình, giới hạn cạnh dài nhất = max_side."""
    if not image_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {image_path}")

    pil_img = Image.open(image_path).convert("RGB")
    orig_size = pil_img.size  # (W, H)

    if max_side > 0 and max(pil_img.size) > max_side:
        scale = max_side / float(max(pil_img.size))
        new_w = max(32, int(round(pil_img.width * scale)))
        new_h = max(32, int(round(pil_img.height * scale)))
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    rgb = np.asarray(pil_img, dtype=np.uint8)
    gray = to_grayscale(rgb)
    return rgb, gray, orig_size


def run_comparison_on_image(
    image_path: Path,
    max_side: int = 320,
    d0: float = 35.0,
    order: int = 2,
    sigma: float = 1.4,
    noise_mode: str = "none",
    noise_level: float = 25.0,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Chạy đầy đủ so sánh Miền Không gian vs Miền Fourier trên 1 ảnh bất kỳ và xuất hình PNG."""
    rgb, gray, orig_size = load_arbitrary_image(image_path, max_side=max_side)

    work_img = gray
    noise_desc = "Ảnh gốc (không thêm nhiễu)"
    if noise_mode == "gaussian":
        work_img = add_gaussian_noise(gray, sigma=noise_level, seed=42)
        noise_desc = f"Thêm nhiễu Gaussian (σ={noise_level:g})"
    elif noise_mode == "periodic":
        # Đưa nhẹ vào khoảng trung gian để sóng sin không bị cắt đỉnh 0/255
        work_mid = 45.0 + (gray / 255.0) * 165.0
        work_img = add_periodic_noise(work_mid, amplitude=noise_level, freq_pairs=((22.0, 18.0), (-18.0, 26.0)))
        noise_desc = f"Thêm nhiễu tuần hoàn (A={noise_level:g})"

    # Nhóm Miền Không gian
    spatial_specs = [
        ("Sobel (NMS)", lambda im: sobel_edge(im, apply_nms=True)),
        ("Prewitt (NMS)", lambda im: prewitt_edge(im, apply_nms=True)),
        ("Laplacian", lambda im: laplacian_edge(im, use_8_neighbor=True)),
        (f"LoG (σ={sigma:g})", lambda im: log_edge(im, sigma=sigma)),
        (f"Canny (σ={sigma:g})", lambda im: canny_edge(im, sigma=sigma)),
    ]

    # Nhóm Miền Fourier (nếu có nhiễu tuần hoàn thì thay Freq-LoG bằng Notch + Freq-LoG)
    fourier_specs = [
        (f"Ideal HPF (D0={d0:g})", lambda im: fourier_hpf_edge(im, filter_type="ideal", d0=d0)),
        (f"Butterworth (n={order})", lambda im: fourier_hpf_edge(im, filter_type="butterworth", d0=d0, order=order)),
        (f"Gaussian HPF (D0={d0:g})", lambda im: fourier_hpf_edge(im, filter_type="gaussian", d0=d0)),
        ("Freq-Sobel (NMS)", lambda im: fourier_sobel_edge(im, apply_nms=True)),
    ]
    if noise_mode == "periodic":
        fourier_specs.append(
            ("Notch + Freq-LoG", lambda im: fourier_notch_then_edge(im, sigma_log=sigma, notch_radius=9.0))
        )
    else:
        fourier_specs.append((f"Freq-LoG (σ={sigma:g})", lambda im: fourier_log_edge(im, sigma=sigma)))

    spatial_out: List[Tuple[str, np.ndarray, float, int]] = []
    fourier_out: List[Tuple[str, np.ndarray, float, int]] = []
    spectrum_log: Optional[np.ndarray] = None
    summary_rows: List[Dict[str, Any]] = []

    for domain, specs, bucket in (("Không gian", spatial_specs, spatial_out), ("Fourier", fourier_specs, fourier_out)):
        for name, fn in specs:
            t0 = time.perf_counter()
            res = fn(work_img)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            edges = res["edges"]
            n_px = int(edges.sum())
            if spectrum_log is None and "spectrum_orig_log" in res:
                spectrum_log = res["spectrum_orig_log"]
            bucket.append((name, edges, dt_ms, n_px))
            summary_rows.append(
                {
                    "domain": domain,
                    "method": name,
                    "edge_pixels": n_px,
                    "edge_ratio_pct": round(100.0 * n_px / float(edges.size), 2),
                    "time_ms": round(dt_ms, 2),
                }
            )

    # Vẽ lưới so sánh 2 hàng x 6 cột
    cols = 6
    aspect = work_img.shape[0] / float(work_img.shape[1])
    fig_w = 16.5
    fig_h = max(6.4, 2.0 * (fig_w / cols) * aspect + 1.9)
    fig, axes = plt.subplots(2, cols, figsize=(fig_w, fig_h), dpi=180)

    # Cột 0: Ảnh đầu vào & Phổ Fourier 2D
    if noise_mode == "none":
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title(f"Ảnh đầu vào\n({work_img.shape[1]}×{work_img.shape[0]})", fontsize=9, fontweight="bold")
    else:
        axes[0, 0].imshow(work_img, cmap="gray", vmin=0, vmax=255)
        axes[0, 0].set_title(f"Ảnh đầu vào\n({noise_desc})", fontsize=8.5, fontweight="bold")
    axes[0, 0].axis("off")

    if spectrum_log is not None:
        axes[1, 0].imshow(spectrum_log, cmap="magma")
        axes[1, 0].set_title("Phổ Fourier 2D\nlog(1 + |F(u,v)|)", fontsize=9, fontweight="bold", color="#660066")
    axes[1, 0].axis("off")

    for i, (name, edges, dt_ms, n_px) in enumerate(spatial_out, start=1):
        axes[0, i].imshow(edges, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"[Không gian] {name}\n{n_px} px | {dt_ms:.1f} ms", fontsize=8.3, color="#0b5394")
        axes[0, i].axis("off")

    for i, (name, edges, dt_ms, n_px) in enumerate(fourier_out, start=1):
        axes[1, i].imshow(edges, cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"[Fourier] {name}\n{n_px} px | {dt_ms:.1f} ms", fontsize=8.3, color="#990000")
        axes[1, i].axis("off")

    fig.suptitle(
        f"Demo Đề 23 — Ảnh: {image_path.name} (gốc {orig_size[0]}×{orig_size[1]}) | {noise_desc}",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.02, hspace=0.30, wspace=0.08)

    if out_path is None:
        out_path = ROOT / "results" / f"demo_{image_path.stem}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "out_path": out_path,
        "summary": summary_rows,
        "processed_shape": work_img.shape,
        "orig_size": orig_size,
    }


def print_summary_table(image_path: Path, result: Dict[str, Any]) -> None:
    print(f"\n=== KẾT QUẢ DEMO TRÊN ẢNH: {image_path} ===")
    print(f"Kích thước gốc: {result['orig_size'][0]}x{result['orig_size'][1]} -> xử lý: {result['processed_shape'][1]}x{result['processed_shape'][0]}")
    print(f"{'Miền':<12} | {'Thuật toán':<24} | {'Số pixel biên':>13} | {'Tỷ lệ (%)':>9} | {'Thời gian (ms)':>14}")
    print("-" * 84)
    for row in result["summary"]:
        print(
            f"{row['domain']:<12} | {row['method']:<24} | {row['edge_pixels']:>13} | "
            f"{row['edge_ratio_pct']:>8.2f}% | {row['time_ms']:>14.2f}"
        )
    print(f"\nĐã lưu ảnh kết quả tại: {result['out_path']}")


def _clean_drag_drop_path(raw: str) -> Path:
    """Làm sạch đường dẫn khi người dùng kéo-thả tệp vào Terminal macOS/Windows."""
    s = raw.strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1]
    s = s.replace("\\ ", " ")
    return Path(s).expanduser().resolve()


def launch_gui() -> None:
    """Mở giao diện Tkinter chọn ảnh bất kỳ từ máy tính và xem ngay kết quả so sánh."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Demo Đề 23 — So sánh Phát hiện Biên: Miền Không gian vs Miền Fourier")
    root.geometry("1260x780")

    selected_path_var = tk.StringVar(value="")
    d0_var = tk.DoubleVar(value=35.0)
    order_var = tk.IntVar(value=2)
    sigma_var = tk.DoubleVar(value=1.4)
    max_side_var = tk.IntVar(value=320)
    noise_mode_var = tk.StringVar(value="none")
    noise_level_var = tk.DoubleVar(value=25.0)
    status_var = tk.StringVar(value="Chọn một ảnh bất kỳ trên máy tính rồi nhấn 'Chạy So sánh 2 miền'.")

    last_out_path: Dict[str, Optional[Path]] = {"path": None}
    preview_ref: Dict[str, Any] = {"photo": None}

    # Thanh điều khiển phía trên
    ctrl = ttk.Frame(root, padding=10)
    ctrl.pack(fill=tk.X)

    def browse_file() -> None:
        path = filedialog.askopenfilename(
            title="Chọn ảnh bất kỳ để phát hiện biên",
            filetypes=[
                ("Tệp ảnh", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        if path:
            selected_path_var.set(path)
            status_var.set(f"Đã chọn ảnh: {Path(path).name} — nhấn 'Chạy So sánh 2 miền'.")

    ttk.Button(ctrl, text="Chọn ảnh bất kỳ...", command=browse_file).grid(row=0, column=0, padx=4, pady=4, sticky="w")
    ttk.Entry(ctrl, textvariable=selected_path_var, width=62).grid(row=0, column=1, columnspan=5, padx=4, pady=4, sticky="ew")

    # Dòng tham số
    ttk.Label(ctrl, text="Tần số cắt D0:").grid(row=1, column=0, padx=4, pady=4, sticky="e")
    ttk.Entry(ctrl, textvariable=d0_var, width=8).grid(row=1, column=1, padx=4, pady=4, sticky="w")

    ttk.Label(ctrl, text="Bậc Butterworth n:").grid(row=1, column=2, padx=4, pady=4, sticky="e")
    ttk.Entry(ctrl, textvariable=order_var, width=6).grid(row=1, column=3, padx=4, pady=4, sticky="w")

    ttk.Label(ctrl, text="Sigma (LoG/Canny):").grid(row=1, column=4, padx=4, pady=4, sticky="e")
    ttk.Entry(ctrl, textvariable=sigma_var, width=6).grid(row=1, column=5, padx=4, pady=4, sticky="w")

    ttk.Label(ctrl, text="Cạnh tối đa (px):").grid(row=2, column=0, padx=4, pady=4, sticky="e")
    ttk.Combobox(ctrl, textvariable=max_side_var, values=[256, 320, 400, 512], width=7, state="readonly").grid(
        row=2, column=1, padx=4, pady=4, sticky="w"
    )

    ttk.Label(ctrl, text="Thử thêm nhiễu:").grid(row=2, column=2, padx=4, pady=4, sticky="e")
    ttk.Combobox(ctrl, textvariable=noise_mode_var, values=["none", "gaussian", "periodic"], width=10, state="readonly").grid(
        row=2, column=3, padx=4, pady=4, sticky="w"
    )

    ttk.Label(ctrl, text="Mức nhiễu:").grid(row=2, column=4, padx=4, pady=4, sticky="e")
    ttk.Entry(ctrl, textvariable=noise_level_var, width=6).grid(row=2, column=5, padx=4, pady=4, sticky="w")

    # Khung hiển thị kết quả
    img_frame = ttk.Frame(root, padding=(10, 4))
    img_frame.pack(fill=tk.BOTH, expand=True)
    img_label = ttk.Label(img_frame, text="Kết quả so sánh sẽ hiển thị tại đây", anchor="center")
    img_label.pack(fill=tk.BOTH, expand=True)

    def run_now() -> None:
        raw_p = selected_path_var.get().strip()
        if not raw_p:
            messagebox.showwarning("Chưa chọn ảnh", "Vui lòng chọn một ảnh bất kỳ trên máy tính trước!")
            return
        img_path = _clean_drag_drop_path(raw_p)
        if not img_path.exists():
            messagebox.showerror("Lỗi đường dẫn", f"Không tìm thấy tệp ảnh:\n{img_path}")
            return

        status_var.set("Đang chạy 10 thuật toán (Miền Không gian & Miền Fourier tự cài đặt)...")
        root.update_idletasks()
        try:
            res = run_comparison_on_image(
                image_path=img_path,
                max_side=int(max_side_var.get()),
                d0=float(d0_var.get()),
                order=int(order_var.get()),
                sigma=float(sigma_var.get()),
                noise_mode=noise_mode_var.get(),
                noise_level=float(noise_level_var.get()),
            )
        except Exception as exc:
            messagebox.showerror("Lỗi xử lý", str(exc))
            status_var.set(f"Lỗi: {exc}")
            return

        out_p = res["out_path"]
        last_out_path["path"] = out_p
        print_summary_table(img_path, res)

        # Hiển thị ảnh kết quả co vừa khung cửa sổ
        pil_out = Image.open(out_p)
        max_w = max(800, img_frame.winfo_width() - 20)
        max_h = max(460, img_frame.winfo_height() - 20)
        pil_out.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_out)
        preview_ref["photo"] = photo
        img_label.configure(image=photo, text="")
        status_var.set(f"Hoàn tất! Đã lưu kết quả tại: {out_p}")

    def save_as() -> None:
        if last_out_path["path"] is None or not last_out_path["path"].exists():
            messagebox.showinfo("Chưa có kết quả", "Hãy chạy so sánh trước khi lưu hình.")
            return
        dest = filedialog.asksaveasfilename(
            title="Lưu ảnh kết quả so sánh",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
            initialfile=last_out_path["path"].name,
        )
        if dest:
            Image.open(last_out_path["path"]).save(dest)
            status_var.set(f"Đã lưu bản sao kết quả tại: {dest}")

    btn_box = ttk.Frame(ctrl)
    btn_box.grid(row=0, column=6, rowspan=3, padx=12, sticky="ns")
    ttk.Button(btn_box, text="Chạy So sánh 2 miền", command=run_now).pack(fill=tk.X, pady=4)
    ttk.Button(btn_box, text="Lưu hình kết quả...", command=save_as).pack(fill=tk.X, pady=4)

    status_bar = ttk.Label(root, textvariable=status_var, relief=tk.SUNKEN, anchor="w", padding=(8, 4))
    status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demo Đề 23: Chạy so sánh phát hiện biên Miền Không gian vs Miền Fourier trên 1 ảnh bất kỳ."
    )
    parser.add_argument("positional_image", nargs="?", default=None, help="Đường dẫn tới 1 ảnh bất kỳ (.jpg, .png, ...)")
    parser.add_argument("--image", "-i", dest="image", default=None, help="Đường dẫn ảnh đầu vào (tương đương tham số vị trí)")
    parser.add_argument("--out", "-o", dest="out", default=None, help="Đường dẫn lưu hình kết quả PNG")
    parser.add_argument("--max-side", type=int, default=320, help="Giới hạn cạnh dài nhất để xử lý nhanh (mặc định: 320)")
    parser.add_argument("--d0", type=float, default=35.0, help="Tần số cắt D0 cho bộ lọc HPF miền Fourier (mặc định: 35)")
    parser.add_argument("--order", type=int, default=2, help="Bậc lọc Butterworth n (mặc định: 2)")
    parser.add_argument("--sigma", type=float, default=1.4, help="Tham số làm mượt sigma cho LoG & Canny (mặc định: 1.4)")
    parser.add_argument(
        "--noise",
        choices=["none", "gaussian", "periodic"],
        default="none",
        help="Tuỳ chọn thêm nhiễu để kiểm thử ngay (none / gaussian / periodic)",
    )
    parser.add_argument("--noise-level", type=float, default=25.0, help="Mức nhiễu (σ cho Gaussian hoặc biên độ cho Periodic)")
    parser.add_argument("--gui", action="store_true", help="Mở giao diện cửa sổ chọn ảnh bất kỳ từ máy tính")
    parser.add_argument("--cli", action="store_true", help="Chế độ nhập/kéo-thả đường dẫn ảnh trực tiếp trên Terminal")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_image = args.image or args.positional_image

    if args.gui or (raw_image is None and not args.cli):
        launch_gui()
        return

    if raw_image is None and args.cli:
        raw_image = input("Nhập hoặc kéo-thả đường dẫn ảnh bất kỳ vào đây rồi nhấn Enter: ").strip()

    img_path = _clean_drag_drop_path(raw_image)
    out_path = Path(args.out).expanduser().resolve() if args.out else None

    result = run_comparison_on_image(
        image_path=img_path,
        max_side=args.max_side,
        d0=args.d0,
        order=args.order,
        sigma=args.sigma,
        noise_mode=args.noise,
        noise_level=args.noise_level,
        out_path=out_path,
    )
    print_summary_table(img_path, result)


if __name__ == "__main__":
    main()
