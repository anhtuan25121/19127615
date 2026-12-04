# Decisions

| ID | Quyết định | Lý do | Trạng thái |
|---|---|---|---|
| D01 | Part A: Time Series (weather đa biến, daily, ≥ 2 năm); Part B: Image (bệnh lá cây) | Phạm vi được duyệt; đa biến phục vụ Granger | Hướng đã duyệt; dataset cụ thể chưa xác minh (T02) |
| D02 | Python 3.11 trong `.venv` | Ưu tiên của đồ án; bộ version đã resolve cho 3.11 | Chờ cài 3.11 (T01) |
| D03 | Jupyter Book 1.x (`jupyter-book<2`) | Khớp cấu trúc `_config.yml`, `_toc.yml` sẵn có; 2.x dùng cấu hình khác | Áp dụng |
| D04 | Pillow + scikit-image cho ảnh, không dùng OpenCV | Một thư viện cho SSIM, PSNR, Sobel, Prewitt, Canny | Phụ thuộc D05 |
| D05 | Thư viện ngoài danh sách đề bài: `scikit-image` (SSIM, PSNR, edges), `ImageHash` (pHash), `arch` (PP test); công cụ: `jupyter-book`, `ipykernel`, `pytest`. `holidays` được nêu ở A5 | Cần cho kỹ thuật cụ thể | **Chờ sinh viên/giảng viên xác nhận** |
| D06 | STL residual thresholding thay 1D Autoencoder; Logistic Regression cho ablation; so sánh cả 4 color space; làm Granger, PCA nâng cao, edge detection | Đơn giản, CPU, dễ giải thích | Đã duyệt |
| D07 | Imputation hai phía chỉ dùng trong thí nghiệm A2; pipeline dự báo chỉ dùng cách điền causal | Tránh leakage | Đề xuất |
| D08 | Feature từ rolling/phân rã dùng cho dự báo chỉ tính từ dữ liệu đến thời điểm t; STL toàn chuỗi chỉ để phân tích | Tránh leakage | Đề xuất, chốt cách làm ở T16 |
| D09 | Seed 42; chronological split cho A; dedup trước split và augmentation chỉ trên train cho B | Tái sản xuất, tránh leakage | Đã duyệt |
| D10 | Chưa thêm thư viện tải dữ liệu (Kaggle/Hugging Face), TensorFlow, PyTorch, missingno, imbalanced-learn, nltk/spacy | Chỉ thêm khi thực sự dùng | Xét lại ở T02, T20 |
