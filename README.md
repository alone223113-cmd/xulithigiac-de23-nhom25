# Đề 23: So sánh Phát hiện Biên trong Miền Không gian và Miền Fourier

Dự án tự cài đặt **100% từ đầu bằng NumPy thuần** (không dùng `OpenCV`, `SciPy`, `scikit-image` hay `numpy.fft`), dùng để so sánh lý thuyết, trực quan và định lượng giữa phát hiện biên trong **miền không gian (Spatial Domain)** và **miền tần số / Fourier (Frequency Domain)**.

## Cấu trúc thư mục

```text
xulithigiac/
├── requirements.txt           # numpy, matplotlib, pillow
├── data/                      # Bộ ảnh tự sinh (synthetic/, realistic/) + custom/ để thêm ảnh ngoài
├── src/
│   ├── core_ops.py            # Tích chập 2D, đệm biên, kernel Gaussian & LoG tự cài đặt
│   ├── fft_scratch.py         # Cooley-Tukey Radix-2 FFT/IFFT 1D & 2D, fftshift tự cài đặt
│   ├── postprocess.py         # Ngưỡng Otsu, phân vị, NMS, Hysteresis BFS, Zero-Crossing
│   ├── spatial.py             # Sobel, Prewitt, Scharr, Laplacian, LoG, Canny (miền không gian)
│   ├── fourier.py             # IHPF, BHPF, GHPF, Band-Pass, Freq-Sobel, Freq-LoG, Notch Reject
│   ├── datasets.py            # Tạo ảnh tổng hợp có Ground Truth, ảnh cảnh mô phỏng, tạo nhiễu
│   ├── metrics.py             # Exact EDT (O(H*W)), PFOM, Precision/Recall/F1/IoU, PSNR, Benchmark
│   └── visualize.py           # Vẽ toàn bộ 8 nhóm biểu đồ chất lượng cao (PNG 200 DPI)
├── tests/
│   └── verify_math.py         # Kiểm chứng toán học (FFT, Parseval, Định lý tích chập, EDT)
├── experiments/
│   └── run_all.py             # Chạy đủ 4 thí nghiệm, xuất CSV & PNG vào results/
└── results/                   # Kết quả số liệu (.csv) và hình ảnh minh hoạ (.png)
```

## Cách chạy

1. **Kiểm chứng toán học & đảm bảo không dùng thư viện có sẵn:**
   ```bash
   python3 tests/verify_math.py
   ```

2. **Chạy toàn bộ 4 thí nghiệm (tạo dữ liệu, tính bảng số liệu CSV & xuất biểu đồ PNG):**
   ```bash
   python3 experiments/run_all.py
   ```

3. **Chạy Demo trực tiếp trên BẤT KỲ ảnh nào từ máy tính (`demo.py`):**
   - **Mở cửa sổ giao diện chọn ảnh bất kỳ (macOS/Windows/Linux):**
     ```bash
     python3 demo.py
     ```
   - **Hoặc truyền thẳng đường dẫn ảnh qua dòng lệnh (không cần copy vào `data/`):**
     ```bash
     python3 demo.py /duong/dan/toi/anh_bat_ky.jpg
     python3 demo.py --image ~/Desktop/anh.png --d0 35 --order 2 --sigma 1.4 --noise periodic --noise-level 55
     ```
   - **Hoặc nhập/kéo-thả ảnh trực tiếp vào Terminal:**
     ```bash
     python3 demo.py --cli
     ```

4. **Thêm ảnh thực tế vào bộ thí nghiệm chính (tuỳ chọn):**
   Copy ảnh `.png`/`.jpg` vào `data/custom/` rồi chạy lại `python3 experiments/run_all.py` — chương trình sẽ tự động tạo thêm biểu đồ so sánh `results/fig2c_custom_<ten_anh>.png`.
