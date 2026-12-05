# Báo cáo tổng hợp: so sánh, thảo luận và hạn chế

CSC14004 - Data Mining and Applications. Sinh viên: Nguyễn Anh Tuấn, MSSV 19127615.

## 1. Cách đọc số liệu

Báo cáo này viết tay từ các kết quả đã thực thi; nó không chạy lại thí nghiệm. Có hai nguồn số:

| Nguồn | Ý nghĩa | Phạm vi đã có |
|---|---|---|
| **Windows (tham chiếu)** | Chạy trên máy phát triển; là số được viết trong phần chữ của các chương | A1 - A8, B1 - B8 |
| **CI Linux** | Đọc từ các trang đã xuất bản bởi GitHub Actions run 17 (commit `5ce19fa`) | A2 - A4, A6 - A8, B2 - B6 |

**Trạng thái kiểm chứng CI (lúc viết, 2026-12-05):** số B7 và B8 dưới đây là số Windows và **chưa được đối chiếu với kết quả trên Linux**. Run 18 trượt ở B7; traceback gốc không khôi phục được. Bản sửa nằm ở commit `8b4ef17`; lúc viết báo cáo chưa có run nào chạy xong để xác nhận. GitHub Pages chỉ được cập nhật khi toàn bộ book build thành công, nhưng build thành công cũng chưa có nghĩa số Linux đã được đối chiếu với báo cáo này.

Các bảng trên trang web của từng chương được code in lại ở mỗi lần build, nên có thể lệch nhẹ so với báo cáo này. Chỉ số phân loại viết theo thứ tự **accuracy / macro F1 / balanced accuracy**; **macro F1 validation** là tiêu chí chọn. Test chỉ dùng để mô tả.

## Part A - Time Series

Dữ liệu: NASA POWER, một điểm lưới tại Delhi, 2015-2025, 4018 ngày, 7 biến; biến mục tiêu `T2M` (°C).

### A1. EDA ([chương](../timeseries/a1_eda.ipynb))

- Không thiếu ngày. `T2M`: trung bình 25.342, độ lệch chuẩn 7.667, min 7.48, max 41.23.
- ACF có ý nghĩa ở cả 36 lag (lag 1: 0.987); PACF đáng kể ở lag 1, 2, 3. ACF dài hạn đạt đáy ở lag 183 và đỉnh ở lag 363, thể hiện mùa vụ năm.

### A2. Imputation ([chương](../timeseries/a2_imputation.ipynb))

Che 5% giá trị theo MCAR (201 điểm, seed 42). Số Windows và Linux trùng nhau.

| Phương pháp | MAE | RMSE | Ljung-Box p (h = 10) |
|---|---:|---:|---:|
| Linear | 0.6039 | 0.8105 | 0.991 |
| Cubic spline | 0.6019 | 0.8439 | 0.815 |
| Polynomial bậc 3 | 0.6151 | 0.8652 | 0.864 |
| Polynomial bậc 2 | 0.6915 | 0.9286 | 0.634 |
| Forward fill | 0.9338 | 1.2386 | 0.388 |

Qua 30 seed, RMSE trung bình của Linear (0.823) và Cubic spline (0.834) rất gần nhau, Linear đứng đầu 16/30 lần: nên coi ba phương pháp đầu gần ngang nhau. Linear được chọn vì đơn giản và không overshoot. Không bác bỏ H0 của Ljung-Box **không** chứng minh phần dư độc lập. Linear, polynomial và spline dùng giá trị tương lai nên chỉ dùng cho phân tích ngoại tuyến.

### A3. Tính dừng ([chương](../timeseries/a3_stationarity.ipynb))

Chuỗi gốc (n = 4018): ADF -5.345 (p < 0.0001), KPSS 0.0366 (p > 0.10), PP -4.359 (p = 0.0003). Chuỗi gốc và mọi biến đổi (diff 1, diff 2, log, Box-Cox, seasonal diff) đều cho cùng quyết định "không phát hiện unit root".

**Thảo luận.** Ba kiểm định không phát hiện mùa vụ cố định: trung bình tháng giải thích 89.0% phương sai chuỗi gốc mà chuỗi vẫn qua cả ba test. Vì vậy kết quả test không đủ để chọn biến đổi. Đề xuất sai phân bậc 1 khi cần chuỗi gần dừng; không dùng log, Box-Cox; diff 2 có dấu hiệu over-differencing.

### A4. Decomposition ([chương](../timeseries/a4_decomposition.ipynb))

Chu kỳ 365; so sánh trên 3654 ngày chung.

| Phương pháp | Residual variance ratio | RMSE residual (°C) |
|---|---:|---:|
| Additive | 0.0638 | 1.938 |
| Multiplicative (quy về °C) | 0.0640 | 1.941 |
| STL (robust) | 0.0629 | 1.925 |

Ba phương pháp gần như ngang nhau về variance ratio. STL được chọn vì có residual ở mọi ngày, cho mùa vụ đổi dần và robust, không phải vì tỷ số thấp hơn. Residual còn tự tương quan mạnh (ACF lag 1 từ 0.81 đến 0.83).

### A5. Feature engineering ([chương](../timeseries/a5_features.ipynb))

20 đặc trưng: 4 cyclical (day-of-week, month), `is_holiday` (thư viện `holidays`, IN/DL), và mean, std, min, max, skewness trailing ở cửa sổ 7, 30, 90. Còn 3928 hàng có đủ đặc trưng và target. Kiểm tra leakage bằng cách đổi dữ liệu tương lai: không ô nào trong quá khứ thay đổi.

### A6. Anomaly detection ([chương](../timeseries/a6_anomaly.ipynb))

| Phương pháp | Số ngày bị gắn cờ | Tỷ lệ |
|---|---:|---:|
| Z-score trên chuỗi deseasonalized, \|z\| > 3 | 61 / 4018 | 1.52% |
| Isolation Forest, cửa sổ 7 ngày, contamination 0.01 | 41 / 4012 | 1.02% |
| STL residual, median/MAD, \|M\| > 3.5 | 85 / 4018 | 2.12% |

Jaccard: Z-score với STL residual 0.698; Isolation Forest chỉ 0.109 và 0.096. Isolation Forest chạy trên giá trị `T2M` thô nên chủ yếu gắn cờ các mức nhiệt cực trị, còn hai phương pháp kia tìm lệch so với mùa. **Không có nhãn thật**, nên không thể nói phương pháp nào chính xác hơn. Không xóa quan sát nào. STL residual thresholding được dùng thay 1D autoencoder.

### A7. Forecasting t+1 ([chương](../timeseries/a7_forecasting.ipynb))

Chia theo thời gian: train 2722, validation 602, test 604 mẫu. p = 6 (từ PACF trên train). Random Forest Regressor, cấu hình chốt trên validation. Số Windows và Linux trùng nhau đến 3 chữ số thập phân.

| Mô hình | Test MAE (°C) | Test RMSE (°C) |
|---|---:|---:|
| Persistence | 0.818 | 1.098 |
| M1: lag | 0.894 | 1.175 |
| M2: lag + cyclical | 0.880 | 1.161 |
| M3: + rolling | 0.877 | 1.150 |
| M4: + holiday | 0.886 | 1.160 |
| M5: + decomposition causal | 0.880 | 1.165 |
| **Final (M2 đã chỉnh)** | **0.858** | **1.123** |

Trên validation, mô hình final tốt hơn persistence 2.0% RMSE (1.192 so với 1.215), nhưng trên test **kém hơn 2.3%**. Kết luận: Random Forest **không vượt** persistence; đặc trưng thêm vào không tạo cải thiện đáng kể so với chỉ dùng lag. Kết luận này chỉ đúng cho một địa điểm, đầu vào từ `T2M` và lịch, horizon một ngày. Chưa có khoảng tin cậy cho chênh lệch RMSE.

### A8. Granger causality ([chương](../timeseries/a8_granger.ipynb))

Lag 4 theo BIC của VAR 7 biến. Trong 42 kiểm định cặp: 40 có ý nghĩa sau Benjamini-Hochberg, 37 sau Holm (Windows và Linux giống nhau). Cả sáu biến Granger-cause `T2M`; effect lớn nhất từ `T2M_MIN` (khoảng 11%), phần lớn còn lại chỉ vài phần trăm.

**Thảo luận.** Granger causality là phụ thuộc dự báo tuyến tính, **không phải nhân quả vật lý**. Với n lớn, p nhỏ không đồng nghĩa effect lớn. Variance theo mùa và residual còn tự tương quan làm p-value kém tin cậy. Ma trận và đồ thị có hướng nằm trong chương.

## Part B - Image

Dữ liệu: PlantVillage, 10 lớp lá cà chua, 18,160 ảnh RGB 256×256.

### B1. EDA ([chương](../image/b1_eda.ipynb))

- Imbalance ratio **14.36** (5357 / 373), vượt xa ngưỡng 3: accuracy một mình dễ gây hiểu nhầm, nên chọn theo macro F1.
- Trung bình pixel R/G/B: 114.7 / 118.7 / 102.1. Cường độ trung bình theo lớp 104.9 - 130.9 (η² khoảng 0.15).
- 14 ảnh trùng tuyệt đối dư. pHash: 22 / 66 / 2133 cặp ở ngưỡng Hamming 2 / 5 / 8. Ở ngưỡng 8 có 929 cặp khác lớp, nên chỉ dùng d ≤ 5.
- pHash chỉ tìm được 1 trên 17,109 cặp cùng lá ở d ≤ 5: không thay được định danh lá.

### B2. Split và baseline ([chương](../image/b2_baseline.ipynb))

- Giữ 18,146 ảnh; chia theo nhóm: train 12,703, validation 2,722, test 2,721. Split đóng băng (SHA-256 `e1389088...b3`).
- Pipeline tham chiếu: RGB 32×32 (BOX), /255, 3072 đặc trưng, Logistic Regression (C = 1.0, lbfgs, tol 1e-4, max_iter 5000).

| Mô hình | Validation | Test |
|---|---|---|
| Đa số | 0.2954 / 0.0456 / 0.1000 | 0.2955 / 0.0456 / 0.1000 |
| Logistic, Windows | 0.7329 / 0.6663 / 0.6580 | 0.7593 / 0.7024 / 0.6942 |
| Logistic, CI Linux | 0.7307 / 0.6633 / 0.6552 | 0.7596 / 0.7030 / 0.6944 |

37.12% ảnh giữ lại không có danh tính lá được xác minh; nhóm phòng ngừa từ tên file không phải mã lá đã xác minh. Split được đổi một lần (vì lo ngại leakage) sau khi đã xem test của split tạm.

### B3. Resize ([chương](../image/b3_resize.ipynb))

| Kích thước | SSIM | PSNR (dB) | Val Windows | Val CI Linux | Test Windows |
|---|---:|---:|---|---|---|
| 32 | 0.4419 | 24.30 | 0.7329 / 0.6663 / 0.6580 | 0.7307 / 0.6633 / 0.6552 | 0.7593 / 0.7024 / 0.6942 |
| 64 | 0.5562 | 26.21 | 0.7241 / 0.6517 / 0.6420 | 0.7212 / 0.6462 / 0.6354 | 0.7325 / 0.6725 / 0.6619 |
| 128 | 0.7190 | 28.65 | 0.6888 / 0.6131 / 0.6016 | 0.6988 / 0.6248 / 0.6146 | 0.6975 / 0.6366 / 0.6256 |

**Chất lượng ảnh và hiệu năng phân loại đi ngược nhau**: SSIM, PSNR tăng theo kích thước nhưng macro F1 giảm. Với mô hình tuyến tính và C cố định, nhiều đặc trưng hơn không có nghĩa là tốt hơn. Cả hai nền tảng chọn **32×32**. Ở 128×128, hai nền tảng lệch nhau khoảng 0.012 macro F1: độ lệch giữa máy có thể lớn hơn ở cấu hình nhiều chiều.

### B4. Color spaces ([chương](../image/b4_color_spaces.ipynb))

| Không gian | PCA k=50, phương sai tích lũy | Val Windows | Val CI Linux | Test Windows |
|---|---:|---|---|---|
| RGB | 0.7993 | 0.7329 / 0.6663 / 0.6580 | 0.7307 / 0.6633 / 0.6552 | 0.7593 / 0.7024 / 0.6942 |
| Grayscale | 0.8226 | 0.4614 / 0.3511 / 0.3407 | 0.4596 / 0.3488 / 0.3391 | 0.4770 / 0.3701 / 0.3591 |
| HSV | 0.7458 | 0.7157 / 0.6289 / 0.6247 | 0.7215 / 0.6352 / 0.6306 | 0.7277 / 0.6598 / 0.6565 |
| LAB | 0.7791 | 0.7432 / 0.6742 / 0.6653 | 0.7443 / 0.6757 / 0.6677 | 0.7681 / 0.7120 / 0.7031 |

Grayscale giữ tỷ lệ phương sai cao nhất nhưng phân loại **kém nhất**: phương sai giữ lại không đo thông tin phân biệt lớp, và tỷ lệ giữa các không gian khác số chiều, khác thang đo không so trực tiếp được. **LAB** được chọn trên cả hai nền tảng (hơn RGB 0.8 điểm macro F1 trên Windows, 1.2 trên Linux). Chênh lệch nhỏ, nên pipeline tham chiếu vẫn là RGB.

### B5. Normalization ([chương](../image/b5_normalization.ipynb))

| Phương pháp | KS D so với N0 | Val Windows | Val CI Linux | Test Windows |
|---|---:|---|---|---|
| N0: x/255 (bằng Min-Max [0,1]) | 0 | 0.7329 / 0.6663 / 0.6580 | 0.7307 / 0.6633 / 0.6552 | 0.7593 / 0.7024 / 0.6942 |
| N2: Min-Max [-1,1] | 0.7322 | 0.7138 / 0.6425 / 0.6362 | 0.7138 / 0.6444 / 0.6381 | 0.7380 / 0.6771 / 0.6722 |
| N3: Z-score toàn tập | 0.4567 | 0.6947 / 0.6197 / 0.6146 | 0.6936 / 0.6194 / 0.6148 | 0.7111 / 0.6505 / 0.6461 |
| N4: Z-score từng kênh | 0.4672 | 0.6888 / 0.6067 / 0.6010 | 0.6932 / 0.6121 / 0.6059 | 0.7078 / 0.6466 / 0.6450 |

KS giữa dữ liệu thô và sau chuẩn hóa: D 0.998, bác bỏ (kể cả sau Holm), p dưới 2.2e-308. Điều này hiển nhiên vì **thang đo đổi**, không nói gì về chất lượng. Giá trị rời rạc, trùng nhau, tương quan và ghép cặp vi phạm giả định, nên p-value chỉ mang tính mô tả; D mới là đại lượng nên đọc. N3 so với N4: D 0.0169, rất nhỏ dù p có ý nghĩa.

Train accuracy tăng từ 0.944 (N0) lên 0.9998 (N3, N4): đổi thang đo làm yếu điều chuẩn L2 khi C cố định, nên khác biệt **không thể quy cho thông tin đầu vào**. Cả hai nền tảng giữ **N0**.

### B6. Augmentation ([chương](../image/b6_augmentation.ipynb))

Sáu họ biến đổi (lật ngang, lật dọc, xoay, crop, nhiễu Gaussian, sáng - tương phản), chỉ áp dụng trên train; mỗi ảnh train sinh một bản.

| Cấu hình | Val Windows | Val CI Linux | Test Windows | Test CI Linux |
|---|---|---|---|---|
| M0: không augment | 0.7329 / 0.6663 / 0.6580 | 0.7307 / 0.6633 / 0.6552 | 0.7593 / 0.7024 / 0.6942 | 0.7596 / 0.7030 / 0.6944 |
| M1: gốc + augment | 0.7359 / 0.6698 / 0.6644 | 0.7370 / 0.6699 / 0.6655 | 0.7530 / 0.6993 / 0.6940 | 0.7508 / 0.6954 / 0.6902 |
| Mdup: gốc nhân đôi (đối chứng) | 0.7245 / 0.6547 / 0.6458 | 0.7274 / 0.6568 / 0.6470 | 0.7468 / 0.6890 / 0.6809 | 0.7490 / 0.6913 / 0.6833 |

t-SNE trên 1,000 ảnh gốc và 1,000 ảnh augment (Windows): tỷ lệ láng giềng thuộc nửa còn lại gần 0.49, tức hai tập trộn lẫn tốt; lật dọc dịch xa nhất.

**Hai nền tảng cho khuyến nghị khác nhau.** Quy tắc định trước: hai cấu hình hòa nếu lệch macro F1 validation không quá 0.005, khi đó chọn M0. Windows: M1 hơn M0 0.0035, nằm trong dung sai, chọn **M0**. CI Linux: M1 hơn M0 0.0066, vượt dung sai, trang xuất bản in **M1** (phần chữ của chương vẫn viết M0 theo Windows). Kết quả này không được ép về một phía. Cách đọc đúng: lợi ích của augmentation **nhỏ, sát ngưỡng và không ổn định giữa các máy**; trên test (mô tả) M1 thấp hơn M0 ở cả hai nền tảng. Đây không phải bằng chứng đủ mạnh để khẳng định augmentation cải thiện mô hình. Các chương B7, B8 vẫn dùng pipeline tham chiếu không augment đã cố định từ trước.

### B7. PCA ([chương](../image/b7_pca.ipynb))

Số Windows, **chưa đối chiếu với CI Linux**. PCA fit đầy đủ trên train, chiếu toàn bộ 18,146 ảnh. 90% / 95% / 99% phương sai cần **160 / 349 / 928** thành phần trên 3072.

| Cấu hình | Số chiều | Validation | Test |
|---|---:|---|---|
| P0: pixel | 3072 | 0.7329 / 0.6663 / 0.6580 | 0.7593 / 0.7024 / 0.6942 |
| P50 | 50 | 0.6686 / 0.5902 / 0.5875 | 0.6806 / 0.5986 / 0.5939 |
| **P90** | 160 | 0.7403 / 0.6754 / 0.6715 | 0.7453 / 0.6918 / 0.6827 |
| P95 | 349 | 0.7428 / 0.6756 / 0.6714 | 0.7596 / 0.7081 / 0.7011 |
| P99 | 928 | 0.7373 / 0.6719 / 0.6653 | 0.7552 / 0.6970 / 0.6870 |

- Khuyến nghị: **P90** (nằm trong dung sai 0.005 so với tốt nhất và ít chiều nhất). Lợi ích thực tế là giảm số chiều và thời gian fit, không phải tăng độ chính xác.
- Purity láng giềng (k = 10, 2,000 ảnh train): PCA 2D 0.237, pixel 0.473, t-SNE 0.499, PCA 50D 0.516, ngẫu nhiên 0.149. PCA 2D tách lớp rất yếu; t-SNE rõ hơn nhưng còn chồng lấn.
- 146 ảnh nền đen đều là Late blight: nền là tín hiệu gây nhiễu có thể bị mô hình khai thác.

### B8. Edge detection ([chương](../image/b8_edges.ipynb))

Số Windows, **chưa đối chiếu với CI Linux**. Sobel, Prewitt, Canny, mỗi loại 2 cấu hình; ANOVA một chiều trên edge density của train.

| Cấu hình | F (df 9, 12693) | η² | Val (chỉ cạnh) | Test (chỉ cạnh) |
|---|---:|---:|---|---|
| S1 | 1041 | 0.425 | 0.4596 / 0.3567 / 0.3533 | 0.4590 / 0.3660 / 0.3570 |
| S2 | 1010 | 0.417 | 0.4802 / 0.3574 / 0.3498 | 0.4936 / 0.3909 / 0.3757 |
| P1 | 1015 | 0.418 | 0.4570 / 0.3573 / 0.3537 | 0.4517 / 0.3570 / 0.3496 |
| P2 | 989 | 0.412 | 0.4827 / 0.3627 / 0.3553 | 0.4917 / 0.3881 / 0.3742 |
| C1 | 826 | 0.369 | 0.4401 / 0.3494 / 0.3445 | 0.4384 / 0.3360 / 0.3318 |
| C2 | 313 | 0.182 | 0.4805 / 0.3759 / 0.3662 | 0.4719 / 0.3789 / 0.3674 |
| **RGB + C2 (E7)** | | | **0.7766 / 0.7173 / 0.7135** | **0.7898 / 0.7381 / 0.7328** |

- Edge density khác nhau giữa các lớp (p dưới 2.2e-308 ở cả sáu cấu hình), nhưng giả định ANOVA bị vi phạm: phụ thuộc trong nhóm (ICC 0.85 - 0.92), phương sai không bằng nhau (tỷ số 12.5 - 169). Welch, Kruskal-Wallis và phân tích một ảnh mỗi (nhóm, lớp) cũng bác bỏ.
- Phân tích thăm dò vành ngoài ảnh cho η² gần bằng cả ảnh: **nền có thể gây nhiễu**.
- η² không phải hiệu năng phân loại: C2 có η² thấp nhất nhưng tốt nhất trong nhóm chỉ dùng cạnh.
- Khuyến nghị: **E7**. Chưa chứng minh mức tăng đến từ triệu chứng bệnh.

## So sánh và thảo luận chung

### Bảng tổng hợp ablation ảnh

Chênh lệch macro F1 validation so với baseline **trên cùng nền tảng** (điểm phần trăm).

| Kỹ thuật | Cấu hình tốt nhất (khác baseline) | Windows | CI Linux |
|---|---|---:|---:|
| Resize | 64×64 | -1.46 | -1.71 |
| Color space | LAB | +0.79 | +1.24 |
| Normalization | Min-Max [-1,1] | -2.38 | -1.89 |
| Augmentation | M1 | +0.35 | +0.66 |
| PCA | P95 | +0.93 | chưa có |
| Edge | RGB + Canny C2 | +5.10 | chưa có |

### Thảo luận

1. **Tiền xử lý phức tạp hơn không tự động tốt hơn.** Ở chuỗi thời gian, persistence thắng Random Forest trên test. Ở ảnh, tăng độ phân giải và Z-score làm macro F1 giảm.
2. **Chỉ số trung gian không thay được đánh giá đầu ra.** SSIM cao hơn (B3), phương sai giữ lại cao hơn (B4), η² cao hơn (B8) hay p-value nhỏ (A8, B5) đều không kéo theo mô hình tốt hơn.
3. **Chênh lệch dưới khoảng 1 điểm macro F1 không kết luận được** với một split và không có khoảng tin cậy; B6 cho thấy chúng có thể đổi khuyến nghị giữa hai máy. Mức tăng của E7 lớn hơn rõ rệt, nhưng nguồn gốc chưa được tách.
4. **Chống leakage** là ràng buộc xuyên suốt: chia theo thời gian và đặc trưng causal (Part A); chia theo nhóm, mọi thống kê fit trên train, augmentation chỉ trên train (Part B).
5. **Tái lập giữa nền tảng.** Seed không đảm bảo kết quả giống hệt: lbfgs dừng theo `tol` sau 1109 vòng (Windows) và 924 vòng (Linux). Nguyên nhân khả dĩ là sai số làm tròn của thư viện đại số tuyến tính, chưa được tách riêng. B7, B8 kiểm tra baseline bằng dung sai kỹ thuật 0.005, đặt theo độ lệch quan sát được của riêng baseline (0.0030); đây không phải ngưỡng tương đương thống kê.

## Hạn chế

**Part A:** một điểm lưới reanalysis; 11 năm; MCAR 5% chủ yếu tạo gap một ngày; không có nhãn dị thường; phân rã và Granger là phân tích hồi cứu; test của A7 đã được xem.

**Part B:** ảnh chụp trong điều kiện kiểm soát, nền có thể gây nhiễu; một split; test được xem nhiều lần qua các chương, nên số test chỉ mang tính mô tả; mô hình tuyến tính với C cố định; 37% ảnh không có định danh lá; kết quả không suy ra được cho CNN hay ảnh ngoài đồng.

**Quy trình và pháp lý:** số B7, B8 chưa đối chiếu với CI Linux; phần số của Part A, B1 và phần chữ B2 - B6 chủ yếu là số Windows; việc dùng thư viện ngoài danh sách đề bài chưa được giảng viên xác nhận; license PlantVillage chưa thống nhất giữa các nguồn (mirror khai CC0-1.0, `mohanty/PlantVillage` khai CC BY-SA 3.0; đồ án áp dụng CC BY-SA 3.0).

## Độ phủ yêu cầu

| Yêu cầu | Nội dung | Chương |
|---|---|---|
| A1 | Time plot, ACF/PACF, rolling 7/30/90 | a1_eda |
| A2 | 5% MCAR, 5 phương pháp, MAE, RMSE, Ljung-Box | a2_imputation |
| A3 | ADF, KPSS, PP, các biến đổi | a3_stationarity |
| A4 | Additive, multiplicative, STL, variance ratio | a4_decomposition |
| A5 | Cyclical, holidays, rolling statistics | a5_features |
| A6 | Z-score, Isolation Forest, STL residual | a6_anomaly |
| A7 | Lag, Random Forest t+1, MAE, RMSE | a7_forecasting |
| A8 (nâng cao) | Granger, ma trận, đồ thị có hướng | a8_granger |
| B1 | Histogram, KDE, imbalance, pHash, intensity | b1_eda |
| B2 | Ablation bằng Logistic Regression | b2_baseline và b3 - b8 |
| B3 | 32/64/128, SSIM, PSNR | b3_resize |
| B4 | RGB, Grayscale, HSV, LAB, PCA k=50 | b4_color_spaces |
| B5 | 4 phương pháp chuẩn hóa, KS test | b5_normalization |
| B6 | Augmentation, t-SNE | b6_augmentation |
| B7 (nâng cao) | Scree plot, 90/95/99%, PCA và t-SNE | b7_pca |
| B8 (nâng cao) | Sobel, Prewitt, Canny, edge density, ANOVA | b8_edges |

## Tái lập

Cài đặt và build theo [README](https://github.com/anhtuan25121/19127615#readme); mã nguồn tại [repository](https://github.com/anhtuan25121/19127615). Dữ liệu được tải bằng code, không commit vào Git; nguồn ghi trong README.
