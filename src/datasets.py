"""Tạo bộ dữ liệu ảnh tổng hợp (có Ground Truth biên chính xác), ảnh cảnh mô phỏng,
nạp ảnh tuỳ chọn từ đĩa và các bộ sinh nhiễu cho thực nghiệm Đề 23.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .core_ops import to_grayscale


@dataclass
class TestImage:
    name: str
    title: str
    image: np.ndarray
    ground_truth: Optional[np.ndarray] = None  # Ảnh biên nhị phân {0, 1} nếu có
    category: str = "synthetic"


def _boundary_from_labels(label_map: np.ndarray) -> np.ndarray:
    """Trích xuất biên 1-pixel chính xác giữa các vùng nhãn khác nhau (4-lân cận)."""
    h, w = label_map.shape
    edges = np.zeros((h, w), dtype=np.uint8)
    # Điểm biên là điểm khác nhãn với lân cận phải hoặc dưới (cho biên mảnh 1-pixel)
    edges[:, :-1] |= (label_map[:, :-1] != label_map[:, 1:]).astype(np.uint8)
    edges[:-1, :] |= (label_map[:-1, :] != label_map[1:, :]).astype(np.uint8)
    return edges


def make_geometric_shapes(size: int = 256) -> TestImage:
    """Ảnh tổng hợp gồm hình vuông, tròn, thoi, tam giác, thanh mảnh với Ground Truth chính xác."""
    yy, xx = np.mgrid[0:size, 0:size]
    labels = np.zeros((size, size), dtype=np.int32)
    img = np.full((size, size), 32.0, dtype=np.float64)

    # 1. Hình chữ nhật góc trên trái
    r1 = (yy >= int(0.10 * size)) & (yy < int(0.42 * size)) & (xx >= int(0.08 * size)) & (xx < int(0.42 * size))
    labels[r1] = 1
    img[r1] = 205.0

    # 2. Hình tròn góc trên phải
    cy, cx, rad = 0.27 * size, 0.72 * size, 0.16 * size
    c1 = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad**2
    labels[c1] = 2
    img[c1] = 235.0

    # Lỗ tròn nhỏ bên trong hình tròn lớn (biên đồng tâm)
    c_in = (yy - cy) ** 2 + (xx - cx) ** 2 <= (0.06 * size) ** 2
    labels[c_in] = 3
    img[c_in] = 65.0

    # 3. Hình thoi (hình vuông xoay 45 độ) góc dưới trái
    dy, dx, dr = 0.72 * size, 0.27 * size, 0.16 * size
    diamond = (np.abs(yy - dy) + np.abs(xx - dx)) <= dr
    labels[diamond] = 4
    img[diamond] = 175.0

    # 4. Tam giác góc dưới phải
    ty0, ty1 = int(0.54 * size), int(0.88 * size)
    tx_center = 0.72 * size
    half_width = np.maximum(0.0, (yy - ty0) / max(1, (ty1 - ty0)) * (0.18 * size))
    tri = (yy >= ty0) & (yy <= ty1) & (np.abs(xx - tx_center) <= half_width)
    labels[tri] = 5
    img[tri] = 150.0

    # 5. Thanh ngang mảnh ở giữa (kiểm tra biên song song gần nhau)
    bar = (yy >= int(0.46 * size)) & (yy < int(0.50 * size)) & (xx >= int(0.28 * size)) & (xx < int(0.72 * size))
    labels[bar] = 6
    img[bar] = 220.0

    gt = _boundary_from_labels(labels)
    return TestImage(
        name="geometric_shapes",
        title="Hình học tổng hợp (Geometric)",
        image=img,
        ground_truth=gt,
        category="synthetic",
    )


def make_checkerboard_and_steps(size: int = 256) -> TestImage:
    """Ảnh kết hợp bàn cờ (tần số cao, góc vuông) và các dải bậc thang tương phản khác nhau."""
    yy, xx = np.mgrid[0:size, 0:size]
    labels = np.zeros((size, size), dtype=np.int32)
    img = np.full((size, size), 40.0, dtype=np.float64)

    # Nửa trên: bàn cờ 6x4 ô nằm trong khung có lề
    margin = int(0.08 * size)
    mid_y = int(0.54 * size)
    tile = max(8, (size - 2 * margin) // 6)
    in_board = (yy >= margin) & (yy < mid_y - margin // 2) & (xx >= margin) & (xx < size - margin)
    bx = (xx - margin) // tile
    by = (yy - margin) // tile
    odd_cell = ((bx + by) % 2) == 1
    labels[in_board & odd_cell] = 1
    labels[in_board & (~odd_cell)] = 2
    img[in_board & odd_cell] = 225.0
    img[in_board & (~odd_cell)] = 55.0

    # Nửa dưới: 4 dải dọc có độ tương phản tăng dần (kiểm tra biên yếu & biên mạnh)
    y0, y1 = int(0.60 * size), int(0.90 * size)
    intensities = [95.0, 140.0, 190.0, 240.0]
    x_edges = np.linspace(margin, size - margin, len(intensities) + 1).astype(int)
    for idx, val in enumerate(intensities):
        mask = (yy >= y0) & (yy < y1) & (xx >= x_edges[idx]) & (xx < x_edges[idx + 1])
        labels[mask] = 10 + idx
        img[mask] = val

    gt = _boundary_from_labels(labels)
    return TestImage(
        name="checkerboard_steps",
        title="Bàn cờ & Bậc tương phản (Checkerboard)",
        image=img,
        ground_truth=gt,
        category="synthetic",
    )


def make_concentric_rings(size: int = 256) -> TestImage:
    """Ảnh các vòng tròn đồng tâm với độ dày giảm dần (kiểm thử đáp ứng đa tần số)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    # Bán kính các vòng có khoảng cách giảm dần từ trong ra ngoài
    radii = [0.08, 0.16, 0.23, 0.29, 0.34, 0.38, 0.42, 0.45]
    radii_px = [rad * size for rad in radii]

    labels = np.zeros((size, size), dtype=np.int32)
    img = np.full((size, size), 35.0, dtype=np.float64)

    prev_r = 0.0
    for i, cur_r in enumerate(radii_px):
        ring = (r >= prev_r) & (r < cur_r)
        if i % 2 == 0:
            labels[ring] = i + 1
            img[ring] = 220.0
        else:
            labels[ring] = 0
            img[ring] = 35.0
        prev_r = cur_r

    gt = _boundary_from_labels(labels)
    return TestImage(
        name="concentric_rings",
        title="Vòng đồng tâm đa tần số (Concentric Rings)",
        image=img,
        ground_truth=gt,
        category="synthetic",
    )


def make_architecture_scene(size: int = 256) -> TestImage:
    """Ảnh cảnh kiến trúc đô thị mô phỏng (nhiều cạnh thẳng, cửa sổ nhỏ, mái chéo, nền trời gradient)."""
    yy, xx = np.mgrid[0:size, 0:size]
    # Nền trời chuyển sắc mượt (tần số rất thấp)
    img = 195.0 - 55.0 * (yy / float(size))

    # Mặt trời / mây mềm tần số thấp
    sun = np.exp(-(((yy - 0.18 * size) ** 2 + (xx - 0.80 * size) ** 2) / (2.0 * (0.07 * size) ** 2)))
    img = np.clip(img + 45.0 * sun, 0.0, 255.0)

    # Tòa nhà 1 (trái) với lưới cửa sổ
    b1 = (yy >= int(0.32 * size)) & (xx >= int(0.06 * size)) & (xx < int(0.34 * size))
    img[b1] = 88.0 + 12.0 * np.sin(2.0 * np.pi * yy[b1] / 14.0) * 0.2
    for wy in range(int(0.36 * size), int(0.92 * size), int(0.08 * size)):
        for wx in range(int(0.09 * size), int(0.31 * size), int(0.06 * size)):
            win = (yy >= wy) & (yy < wy + int(0.045 * size)) & (xx >= wx) & (xx < wx + int(0.035 * size))
            img[win] = 218.0

    # Tòa nhà 2 (giữa, cao, có mái tam giác chéo)
    b2_x0, b2_x1 = int(0.37 * size), int(0.68 * size)
    b2_top = int(0.24 * size)
    b2 = (yy >= b2_top) & (xx >= b2_x0) & (xx < b2_x1)
    img[b2] = 62.0
    # Mái nhọn tam giác
    roof_tip_y = int(0.10 * size)
    roof_cx = 0.5 * (b2_x0 + b2_x1)
    roof_half = np.maximum(0.0, (yy - roof_tip_y) / max(1, (b2_top - roof_tip_y)) * (0.5 * (b2_x1 - b2_x0)))
    roof = (yy >= roof_tip_y) & (yy < b2_top) & (np.abs(xx - roof_cx) <= roof_half)
    img[roof] = 115.0
    # Cột dọc và cửa vòm tòa nhà giữa
    for col_x in range(b2_x0 + int(0.04 * size), b2_x1 - int(0.03 * size), int(0.06 * size)):
        col = (yy >= int(0.30 * size)) & (yy < int(0.86 * size)) & (xx >= col_x) & (xx < col_x + int(0.025 * size))
        img[col] = 178.0

    # Tòa nhà 3 (phải) có bậc thang
    b3 = (yy >= int(0.44 * size)) & (xx >= int(0.71 * size)) & (xx < int(0.95 * size))
    img[b3] = 105.0
    for wy in range(int(0.49 * size), int(0.90 * size), int(0.07 * size)):
        band = (yy >= wy) & (yy < wy + int(0.03 * size)) & (xx >= int(0.74 * size)) & (xx < int(0.92 * size))
        img[band] = 40.0

    # Đường chân trời / mặt đường phía dưới
    road = yy >= int(0.90 * size)
    img[road] = 45.0
    lane = (yy >= int(0.94 * size)) & (yy < int(0.96 * size)) & ((xx // int(0.08 * size)) % 2 == 0)
    img[lane] = 225.0

    return TestImage(
        name="architecture_scene",
        title="Cảnh kiến trúc (Architecture)",
        image=np.clip(img, 0.0, 255.0),
        ground_truth=None,
        category="realistic",
    )


def make_shaded_objects_scene(size: int = 256) -> TestImage:
    """Ảnh các vật thể khối cầu & đồng xu có đổ bóng 3D (biên cong, cường độ thay đổi liên tục)."""
    yy, xx = np.mgrid[0:size, 0:size]
    # Nền bàn có ánh sáng dịu từ góc trên trái
    img = 75.0 + 35.0 * (1.0 - yy / float(size)) * (1.0 - 0.5 * xx / float(size))

    # Vẽ các khối cầu có đổ bóng Lambertian
    spheres = [
        (0.34 * size, 0.30 * size, 0.16 * size, 235.0),
        (0.66 * size, 0.65 * size, 0.19 * size, 215.0),
        (0.28 * size, 0.72 * size, 0.11 * size, 195.0),
        (0.70 * size, 0.26 * size, 0.10 * size, 225.0),
    ]
    light = np.array([-0.55, -0.55, 0.63])
    light /= np.linalg.norm(light)

    for cy, cx, rad, albedo in spheres:
        # Bóng đổ mềm dịch xuống dưới phải
        sh_dist = np.sqrt((yy - (cy + 0.05 * size)) ** 2 + (xx - (cx + 0.05 * size)) ** 2)
        shadow = np.exp(-np.maximum(0.0, sh_dist - rad * 0.85) ** 2 / (2.0 * (0.025 * size) ** 2))
        img = img * (1.0 - 0.35 * shadow * (sh_dist < rad * 1.18))

        dy = (yy - cy) / rad
        dx = (xx - cx) / rad
        r2 = dx**2 + dy**2
        inside = r2 <= 1.0
        dz = np.sqrt(np.maximum(0.0, 1.0 - r2))
        diffuse = np.maximum(0.15, dx * light[0] + dy * light[1] + dz * light[2])
        img[inside] = albedo * diffuse[inside]

    return TestImage(
        name="shaded_objects",
        title="Vật thể đổ bóng 3D (Shaded Objects)",
        image=np.clip(img, 0.0, 255.0),
        ground_truth=None,
        category="realistic",
    )


def add_gaussian_noise(image: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Thêm nhiễu cộng Gaussian N(0, sigma^2) vào ảnh."""
    if sigma <= 0.0:
        return image.astype(np.float64).copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=image.shape)
    return np.clip(image.astype(np.float64) + noise, 0.0, 255.0)


def add_salt_pepper_noise(image: np.ndarray, amount: float = 0.04, seed: int = 42) -> np.ndarray:
    """Thêm nhiễu muối tiêu (Salt & Pepper) với tỷ lệ tổng amount."""
    if amount <= 0.0:
        return image.astype(np.float64).copy()
    rng = np.random.default_rng(seed)
    out = image.astype(np.float64).copy()
    u = rng.random(image.shape)
    out[u < amount / 2.0] = 0.0
    out[(u >= amount / 2.0) & (u < amount)] = 255.0
    return out


def add_periodic_noise(
    image: np.ndarray,
    amplitude: float = 38.0,
    freq_pairs: Tuple[Tuple[float, float], ...] = ((24.0, 18.0), (-20.0, 28.0)),
) -> np.ndarray:
    """Thêm nhiễu sin tuần hoàn (tạo đỉnh nhọn rõ rệt trong phổ Fourier 2D)."""
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    interference = np.zeros((h, w), dtype=np.float64)
    for fu, fv in freq_pairs:
        interference += np.sin(2.0 * np.pi * (fu * yy / float(h) + fv * xx / float(w)))
    interference *= amplitude / max(1, len(freq_pairs))
    return np.clip(image.astype(np.float64) + interference, 0.0, 255.0)


def load_image_gray(path: Path, target_size: Optional[int] = 256) -> np.ndarray:
    """Đọc ảnh từ đĩa bằng Pillow, chuyển xám float64 [0, 255]."""
    img = Image.open(path)
    if target_size is not None:
        img = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    return to_grayscale(np.asarray(img))


def save_gray_png(image: np.ndarray, path: Path) -> None:
    """Lưu ảnh xám float/uint8 ra tệp PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(image), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def build_default_dataset(data_dir: Path, size: int = 256) -> List[TestImage]:
    """Khởi tạo, lưu ra thư mục data/ và trả về toàn bộ bộ dữ liệu chuẩn + ảnh tuỳ chọn."""
    items: List[TestImage] = [
        make_geometric_shapes(size=size),
        make_checkerboard_and_steps(size=size),
        make_concentric_rings(size=size),
        make_architecture_scene(size=size),
        make_shaded_objects_scene(size=size),
    ]

    # Lưu toàn bộ ảnh sinh sẵn vào data/ để dễ xem và đưa vào báo cáo
    for item in items:
        sub = data_dir / item.category
        save_gray_png(item.image, sub / f"{item.name}.png")
        if item.ground_truth is not None:
            save_gray_png(item.ground_truth * 255.0, sub / f"{item.name}_gt.png")

    # Tự động nạp thêm ảnh người dùng thả vào data/custom/ (nếu có)
    custom_dir = data_dir / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        for img_path in sorted(custom_dir.glob(ext)):
            arr = load_image_gray(img_path, target_size=size)
            items.append(
                TestImage(
                    name=f"custom_{img_path.stem}",
                    title=f"Ảnh ngoài ({img_path.name})",
                    image=arr,
                    ground_truth=None,
                    category="custom",
                )
            )
    return items
