# Tasks

Trạng thái: [x] xong, [ ] chưa làm. Làm theo thứ tự, mỗi lần một task. Tiêu chí chung cho T10–T27: notebook chạy sạch, số liệu được in từ biến, có lý thuyết/công thức và thảo luận tiếng Việt.

## Setup
- [x] **T00 Initialization** — Chấp nhận: các file docs, README, requirements.txt, cấu hình book tối thiểu đã ghi; requirement matrix phủ A1–A8, B1–B8, TECH, SUB; tình trạng Python được báo cáo.
- [x] **T01 Environment** (hoàn thành kỹ thuật; D05 chờ giảng viên xác nhận) — Chấp nhận: có `.venv` Python 3.11; cài requirements.txt thành công; `pip check` sạch; `jupyter-book build book` không lỗi; thư viện bổ sung (D05) được xác nhận.
- [x] **T02 Dataset verification** — Chấp nhận: mỗi dataset có URL, license, số dòng/số ảnh/số lớp, khoảng thời gian, biến, được kiểm tra thực tế; đạt ≥ 2 năm daily và ≥ 5 lớp, ≥ 5000 ảnh; ghi vào DECISIONS và README.
- [ ] **T03 Repository và GitHub Pages** (hoàn thành một phần: chờ deploy; commit/push cần cho phép) — Chấp nhận: repo cá nhân public; workflow build và deploy chạy xanh; trang index truy cập được.
- [ ] **T04 config.py và data_loader.py** — Chấp nhận: tải lại dữ liệu từ đầu bằng một lệnh; chỉ dùng đường dẫn tương đối; không có credentials trong code; có test.

## Part A — Time Series
- [ ] **T10 EDA (A1)** — time plot; ACF/PACF với max lag tính và in ra; rolling mean/std 7/30/90.
- [ ] **T11 Imputation (A2)** — mask MCAR 5% với seed 42; 5 phương pháp; bảng MAE, RMSE, Ljung-Box p-value.
- [ ] **T12 Stationarity (A3)** — bảng ADF/KPSS/PP cho chuỗi gốc và sau từng biến đổi; kết luận khi các test mâu thuẫn.
- [ ] **T13 Decomposition (A4)** — additive, multiplicative, STL; residual variance ratio; lưu chuỗi deseasonalized/detrended.
- [ ] **T14 Features (A5)** — cyclical encoding, holidays, 5 rolling statistics nhiều cửa sổ; test không dùng dữ liệu tương lai.
- [ ] **T15 Anomaly (A6)** — 3 phương pháp; ngưỡng ghi rõ; plot đánh dấu; so sánh và thảo luận nguyên nhân.
- [ ] **T16 Forecasting (A7)** — p chọn từ PACF trên train; chronological split; Random Forest t+1; MAE, RMSE test; có baseline persistence; kiểm tra leakage.
- [ ] **T17 Granger (A8, nâng cao)** — kiểm tra stationarity trước; ma trận p-value; directed graph; nêu rõ không phải nhân quả thực.

## Part B — Image
- [ ] **T20 EDA (B1)** — thống kê lớp và tỷ lệ imbalance; histogram/KDE theo kênh; pHash với ngưỡng, tỷ lệ trùng, cách xử lý; boxplot theo lớp.
- [ ] **T21 Split và baseline ablation (B2)** — split sau khi dedup, nhóm near-duplicate cùng split; Logistic Regression baseline; metric cố định.
- [ ] **T22 Resize (B3)** — 32/64/128; SSIM, PSNR; SSIM curve; ablation; biện luận.
- [ ] **T23 Color spaces (B4)** — 4 không gian; explained variance k=50 (fit trên train); ablation; thảo luận.
- [ ] **T24 Normalization (B5)** — 4 phương pháp; thống kê fit trên train; KS statistic và p-value; ablation.
- [ ] **T25 Augmentation (B6)** — ≥ 5 phép biến đổi, chỉ trên train; t-SNE gốc/augment; ablation.
- [ ] **T26 PCA (B7, nâng cao)** — scree plot; số thành phần 90/95/99%; PCA và t-SNE theo nhãn.
- [ ] **T27 Edges (B8, nâng cao)** — 3 detector × ≥ 2 cấu hình; edge density theo lớp; ANOVA, kiểm tra giả định; ablation.

## Hoàn thiện
- [ ] **T30 Report** — `book/report/report.md`: so sánh định lượng, thảo luận, hạn chế cho cả hai phần; số liệu khớp notebook.
- [ ] **T31 Reproducibility** — môi trường sạch, chạy toàn bộ và build book không lỗi; versions pin đầy đủ; README hoàn chỉnh.
- [ ] **T32 Publish và nộp** — link GitHub Pages mở được ở chế độ ẩn danh; nộp trên Moodle.
- [ ] **T33 Oral defense** — câu hỏi và trả lời cho từng kỹ thuật.
