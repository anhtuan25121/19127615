# Project Plan

CSC14004 — Data Mining and Applications. Đồ án cá nhân: Nguyễn Anh Tuấn (19127615).
Nguồn yêu cầu: [REQUIREMENTS.md](REQUIREMENTS.md). Trạng thái: [PROGRESS.md](PROGRESS.md).

## 1. Mục tiêu
Một Jupyter Book công khai trên GitHub Pages gồm Part A (Time Series, 30%), Part B (Image, 30%); chất lượng mã nguồn và book chiếm 40%.

## 2. Kiến trúc
```
book/
  index.md            trang chủ
  _config.yml, _toc.yml
  timeseries/         notebook Part A (a1_eda ... a8_granger)
  image/              notebook Part B (b1_eda ... b8_edges)
  report/report.md    báo cáo so sánh và thảo luận
src/
  config.py           đường dẫn (pathlib), SEED = 42, tham số chung
  data_loader.py      tải và chuẩn bị dữ liệu, được notebook import
  timeseries/         hàm cho Part A
  image/              hàm cho Part B
data/raw, data/processed   không đưa vào Git
results/              bảng/hình nhỏ cần giữ
tests/                kiểm thử các hàm trong src
.github/workflows/    build và deploy GitHub Pages
```
Luồng: `data_loader` → `data/raw` → hàm trong `src` → notebook (code, in kết quả, thảo luận) → Jupyter Book → GitHub Pages.
Nguyên tắc: hàm đơn giản, không dùng class/framework khi không cần; notebook là nguồn trực tiếp của book.

## 3. Quy ước mỗi kỹ thuật
Markdown lý thuyết và công thức → code → in kết quả lưu trong biến Python → thảo luận tiếng Việt (thuật ngữ English), nêu giả định và hạn chế.

## 4. Requirement matrix
M = bắt buộc; N = [Nâng cao] (điểm thưởng, một phần có trong rubric, dự kiến làm đủ).

### Part A — Time Series
| ID | Loại | Yêu cầu | Task |
|---|---|---|---|
| A1 | M | Dataset ≥ 2 năm, daily/hourly; time plot, nhận xét trend/seasonality/noise; ACF, PACF với max lag cụ thể min(10·log10(n), n/5); rolling mean/std cửa sổ 7, 30, 90. EDA trước tiền xử lý | T02, T10 |
| A2 | M | 5% gap MCAR; forward fill, linear, polynomial bậc 2 và 3, cubic spline; MAE, RMSE; Ljung-Box trên phần dư | T11 |
| A3 | M | ADF, KPSS, PP trên chuỗi gốc với p-value và kết luận; differencing bậc 1 và 2, log, Box-Cox; kiểm định lại sau mỗi biến đổi | T12 |
| A4 | M | Additive, multiplicative decomposition (statsmodels); STL với chu kỳ phù hợp; residual variance ratio; chuỗi deseasonalized, detrended | T13 |
| A5 | M | sin/cos cho day-of-week, month-of-year; `holidays`; rolling mean/std/min/max/skewness nhiều cửa sổ | T14 |
| A6 | M | Z-score trên chuỗi deseasonalized, Isolation Forest trên sliding window, STL residual thresholding; đánh dấu trên time plot; thảo luận nguyên nhân | T15 |
| A7 | M | Lag t−1…t−p (p từ PACF), rolling, time features, chuỗi đã phân rã; Random Forest Regressor dự báo t+1; MAE, RMSE trên test | T16 |
| A8 | N | Granger causality; ma trận nhân quả và directed graph | T17 |

### Part B — Image
| ID | Loại | Yêu cầu | Task |
|---|---|---|---|
| B1 | M | ≥ 5 lớp, ≥ 5000 ảnh; histogram và KDE theo kênh trên toàn tập; tỷ lệ lớp, kiểm tra imbalance > 3×; pHash: tỷ lệ trùng và xử lý; mean/std intensity theo lớp với boxplot | T02, T20 |
| B2 | M | Mọi kỹ thuật được đo định lượng; ablation trước/sau bằng Logistic Regression | T21, T22–T25 |
| B3 | M | Resize 32, 64, 128; SSIM, PSNR so với ảnh gốc; đường cong SSIM; biện luận lựa chọn | T22 |
| B4 | M | RGB, Grayscale, HSV, LAB; explained variance PCA k=50; thảo luận | T23 |
| B5 | M | Min-Max [0,1], Min-Max [−1,1], global Z-score, per-channel Z-score; KS test trước/sau, p-value và diễn giải | T24 |
| B6 | M | Augmentation ≥ 5 phép biến đổi; t-SNE tập gốc so với tập augment | T25 |
| B7 | N | PCA toàn dataset, scree plot, số thành phần cho 90/95/99%; PCA và t-SNE 2D/3D theo nhãn; thảo luận độ tách lớp | T26 |
| B8 | N | Sobel, Prewitt, Canny, mỗi loại ≥ 2 bộ siêu tham số; edge density theo lớp; one-way ANOVA; kết luận | T27 |

### Kỹ thuật (đều bắt buộc)
| ID | Yêu cầu | Task |
|---|---|---|
| TECH1 | Toàn bộ bằng Python; notebook là nguồn của book | T01, mọi task A/B |
| TECH2 | Dùng thư viện trong danh sách; thư viện bổ sung phải được xác nhận | T01 |
| TECH3 | Score, p-value, kết quả số lưu trong biến và in ra | mọi task A/B |
| TECH4 | Mỗi kỹ thuật: lý thuyết/công thức, code, phân tích | mọi task A/B |
| TECH5 | Các chương báo cáo: phân tích so sánh, thảo luận chi tiết | T30 |

### Nộp bài (đều bắt buộc)
| ID | Yêu cầu | Task |
|---|---|---|
| SUB1 | Một repository GitHub cá nhân, lịch sử commit truy xuất được | T03 |
| SUB2 | Một Jupyter Book công khai trên GitHub Pages, đủ nguồn và hướng dẫn build | T03, T32 |
| SUB3 | README: họ tên, MSSV, mô tả dataset, cài đặt/build, link tài nguyên | T02, T31 |
| SUB4 | requirements.txt ghi version cụ thể của toàn bộ thư viện | T01, T31 |
| SUB5 | Dữ liệu lớn public trên Hugging Face/Kaggle, link trong README, không push raw data | T02 |
| SUB6 | Code tải/chuẩn bị dữ liệu trong notebook hoặc file được notebook import | T04 |
| SUB7 | Cấu trúc repository rõ ràng | T00, T31 |
| SUB8 | Book build thành công, chạy sạch từ đầu đến cuối | T31 |
| SUB9 | Nộp link GitHub Pages trên Moodle, giữ ổn định đến hết kỳ chấm | T32 |
| SUB10 | Chuẩn bị vấn đáp | T33 |

## 5. Rubric
| Tiêu chí | Điểm | Task |
|---|---:|---|
| A: stationarity và STL | 10 | T12, T13 |
| A: anomaly và feature matrix | 10 | T14–T16 |
| A: RF forecasting và Granger | 10 | T16, T17 |
| B: pHash, class imbalance, KS | 10 | T20, T24 |
| B: preprocessing đúng, SSIM, PSNR | 10 | T22–T25 |
| B: ablation, PCA, t-SNE | 10 | T21, T23, T25, T26 |
| Mã sạch, tái sản xuất được | 10 | mọi task, T31 |
| Repository, cấu trúc book, README | 10 | T03, T31 |
| Báo cáo phân tích, thảo luận | 20 | T30 |

## 6. Rủi ro phương pháp (xử lý trong task tương ứng)
- Interpolation (trừ forward fill) và STL dùng cả giá trị tương lai: chỉ dùng cho phân tích offline; feature dự báo phải causal (D07, D08).
- Log, Box-Cox, multiplicative decomposition cần dữ liệu dương: nhiệt độ có thể ≤ 0, cần chọn biến phù hợp hoặc ghi rõ phép dịch.
- Ljung-Box trên phần dư tại các vị trí gap không liên tục: nêu rõ định nghĩa residual và hạn chế.
- KS test với rất nhiều pixel cho p-value gần 0, và min-max đổi thang đo nên khác biệt là hiển nhiên: báo cáo thêm KS statistic và diễn giải.
- Dataset ảnh có thể chứa bản augment sẵn hoặc ảnh gần trùng: kiểm tra khi chọn dataset và dùng pHash trước khi split.
- PCA/t-SNE toàn dataset chỉ để khám phá; trong ablation chỉ fit trên train.
