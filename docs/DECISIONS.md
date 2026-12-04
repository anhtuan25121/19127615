# Decisions

| ID | Quyết định | Lý do | Trạng thái |
|---|---|---|---|
| D01 | Part A: Time Series (weather đa biến, daily, ≥ 2 năm); Part B: Image (bệnh lá cây) | Phạm vi được duyệt; đa biến phục vụ Granger | Đã duyệt; dataset chốt ở D11, D12 |
| D02 | Python 3.11 trong `.venv` | Ưu tiên của đồ án | Áp dụng (3.11.9) |
| D03 | Jupyter Book 1.x (`jupyter-book<2`) | Khớp cấu trúc `_config.yml`, `_toc.yml` sẵn có; 2.x dùng cấu hình khác | Áp dụng |
| D04 | Pillow + scikit-image cho ảnh, không dùng OpenCV | Một thư viện cho SSIM, PSNR, Sobel, Prewitt, Canny | Theo D05 |
| D05 | Thư viện ngoài danh sách đề bài: `scikit-image` (SSIM, PSNR, edges), `ImageHash` (pHash), `arch` (PP test); công cụ: `jupyter-book`, `ipykernel`, `pytest`. `holidays` được nêu ở A5 | Cần cho kỹ thuật cụ thể | `scikit-image`, `ImageHash`, `arch`: sinh viên duyệt tạm để cài đặt. **Giảng viên chưa xác nhận** (câu hỏi bên ngoài còn mở) |
| D06 | STL residual thresholding thay 1D Autoencoder; Logistic Regression cho ablation; so sánh cả 4 color space; làm Granger, PCA nâng cao, edge detection | Đơn giản, CPU, dễ giải thích | Đã duyệt |
| D07 | Imputation hai phía chỉ dùng trong thí nghiệm A2; pipeline dự báo chỉ dùng cách điền causal | Tránh leakage | Đề xuất |
| D08 | Feature từ rolling/phân rã dùng cho dự báo chỉ tính từ dữ liệu đến thời điểm t; STL toàn chuỗi chỉ để phân tích | Tránh leakage | Đề xuất, chốt cách làm ở T16 |
| D09 | Seed 42; chronological split cho A; dedup trước split và augmentation chỉ trên train cho B | Tái sản xuất, tránh leakage | Đã duyệt |
| D10 | Chưa thêm thư viện tải dữ liệu (Kaggle/Hugging Face), TensorFlow, PyTorch, missingno, imbalanced-learn, nltk/spacy | Chỉ thêm khi thực sự dùng | Xét lại ở T04, T20 |
| D11 | Part A: NASA POWER Daily Point API, Delhi (28.6139, 77.209), 2015-01-01 → 2025-12-31, `LST`, community `RE`; target `T2M`; biến `T2M_MAX`, `T2M_MIN`, `RH2M`, `PS`, `WS2M`, `PRECTOTCORR`. Dự phòng: HF `EduDevCommons/global-city-climate-daily` @ `af90512`. Loại `ALLSKY_SFC_SW_DWN` | Nguồn chính thức, khớp bản HF trên 30 ngày mẫu; target dương. Đánh đổi: reanalysis | Đã duyệt |
| D12 | Part B: `geraldmc/plantvillage-full` @ `f808f27`, 10 lớp Tomato, dùng toàn bộ ảnh hợp lệ (18,160) | 256×256, có `leaf_id`, imbalance ≈ 14.4. Đánh đổi: nền phòng lab; 6749 ảnh không có nhóm lá thật. Subsample cần duyệt riêng | Đã duyệt |
| D13 | Split ảnh theo nhóm hợp nhất từ `leaf_id` tin cậy (`leaf_grouped = true`) và pHash; không dùng cột `split` có sẵn | `leaf_id` một mình không đủ; pHash cũng không loại hết leakage | Đã duyệt; ngưỡng pHash chốt ở T20 |
| D14 | Áp dụng CC BY-SA 3.0 cho ảnh PlantVillage; ghi nguồn; ghi rõ mirror khai CC0-1.0 | Hai nơi khai license khác nhau | Đã duyệt |
| D15 | Thêm `pyarrow` để đọc parquet; tải file bằng thư viện chuẩn | Một dependency, không cần `datasets`/`huggingface_hub` | Đã duyệt; cài và pin ở T04 |
| D16 | Tải trọn dataset ở T04 | Phạm vi được duyệt | Đã duyệt cho T04 |
| D17 | Deploy bằng GitHub Actions (`.github/workflows/deploy.yml`): `ubuntu-24.04`, Python 3.11, `checkout@v7`, `setup-python@v7`, `configure-pages@v6`, `upload-pages-artifact@v5`, `deploy-pages@v5` | Action chính thức; tag major đã kiểm tra tồn tại; không cần token riêng | Đã viết, **chưa chạy trên GitHub** |
| D18 | `execute_notebooks: force` và build với `-W --keep-going` | Đã thử: không có `-W` thì notebook lỗi vẫn exit 0; `auto` bỏ qua notebook đã có output | Áp dụng. Xem lại thời gian chạy CI khi có notebook nặng (T10+, T20+) |
