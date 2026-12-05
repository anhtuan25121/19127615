# Progress

## Trạng thái hiện tại
T00-T04, T10-T17, T20, T21 (gồm T21B), T22, T23, T24, T25, T26, T27, T30 hoàn thành (T01 về kỹ thuật). Đã có chương A1 (EDA), A2 (imputation), A3 (stationarity), A4 (decomposition), A5 (features), A6 (anomaly), A7 (forecasting), A8 (Granger), B1 (EDA ảnh), B2 (split, baseline) B3 (resize) B4 (không gian màu) B5 (chuẩn hóa), B6 (augmentation), B7 (PCA) và B8 (edge detection). Hotfix T26 cho lỗi CI ở B7 đã sửa cục bộ, **chờ một run GitHub Actions đạt để xác nhận**.

## Nhật ký
### T00 - 2026-12-04
- Viết PROJECT_PLAN, TASKS, DECISIONS, PROGRESS, README, requirements.txt, cấu hình book tối thiểu.
- Môi trường: chỉ có CPython 3.14.6; không có 3.11, conda, uv; chỉ thấy numpy 2.5.1 trong các package của đồ án; chưa có Jupyter Book.
- `pip install --dry-run` (target CPython 3.11, win_amd64, wheel only): resolve thành công 122 package. Chưa cài, chưa import thử. Environment marker được pip đánh giá theo interpreter đang chạy (3.14) nên phải xác nhận lại trong `.venv` 3.11.
- Book **chưa được build**.

### T01 - 2026-12-04 (cập nhật trạng thái, không cài lại)
- Kiểm tra trực tiếp: `.venv` Python 3.11.9; `pip check`: "No broken requirements found"; commit `5e7b7dc`, `main` đồng bộ `origin` (github.com/anhtuan25121/19127615); `book/_build/html/index.html` tồn tại.
- Theo sinh viên báo (không build lại): book build thành công và mở được cục bộ.
- **Hoàn thành về kỹ thuật** dựa trên lần build book cục bộ thành công. `scikit-image`, `ImageHash`, `arch` được sinh viên duyệt tạm; xác nhận của giảng viên (D05) vẫn là câu hỏi bên ngoài còn mở.
- Ghi chú build trong README đã cập nhật; ghi chú "NOT yet installed" ở đầu requirements.txt đã cũ, chưa sửa (sửa ở T04 khi pin `pyarrow`).

### T02 - 2026-12-04
- So sánh 3 ứng viên mỗi phần, xem `docs/DATASETS.md`. Cập nhật README, DECISIONS (D11-D15).
- Đề xuất: A = NASA POWER Delhi (4018 ngày, kiểm tra trên đúng lát dữ liệu Delhi ~0.9 MB); B = PlantVillage Tomato (18,160 ảnh, 10 lớp, theo thống kê HF và ảnh mẫu).
- Không tải trọn dataset ứng viên, không cài package, không commit.
- Chưa tick T02: chờ phê duyệt lựa chọn.
- Ghi chú: yêu cầu đầu phiên gọi việc này là "T01"; theo `docs/TASKS.md` đây là T02.

### T02 phê duyệt - 2026-12-04
- Sinh viên duyệt: A = NASA POWER Delhi 2015-2025, target `T2M`; B = PlantVillage 10 lớp Tomato.
- NASA POWER API chính thức: 7 biến và đơn vị đã kiểm tra; với `LST` khớp bản HF trên 30 ngày mẫu. Dùng API làm nguồn chính.
- Đã đọc hướng dẫn ghi nguồn POWER; ghi hướng dẫn tải lại trong `docs/DATASETS.md`.
- Hai URL parquet theo revision đã pin mở được (đọc 4 byte mỗi file).
- Tick T02. Không tải trọn dataset, không cài package, không commit/push.

### T03 - 2026-12-04 (một phần: chờ deploy)
- Tạo `.github/workflows/deploy.yml`; sửa `_config.yml` (copyright 2026, `force`); `.gitignore` loại toàn bộ `data/`; cập nhật README và chú thích đầu `requirements.txt`.
- Đã kiểm tra cục bộ: YAML hợp lệ theo JSON schema `github-workflow`; `pip check` sạch; clean build `-W --keep-going` exit 0; có `index.html`, footer ghi 2026.
- Thử trên book tạm: notebook lỗi → exit 0 nếu không có `-W`, exit 1 với `force` + `-W`.
- Linux: `pip install --dry-run` (cp311 manylinux, chỉ wheel) resolve thành công. Environment marker được đánh giá theo Windows, nên chỉ CI thật mới xác nhận đầy đủ.
- GitHub API: repository public, `has_pages: false`; URL Pages trả 404.
- Chưa có: commit, push, bật Pages, lần chạy Actions, trang public.
- Ghi chú: `requirements.txt` chỉ pin package trực tiếp, chưa pin dependency gián tiếp (xem lại ở T31).

### T03 hoàn tất - 2026-12-04
- Commit `f7715d4`: workflow "Deploy Jupyter Book" `completed / success` ([run](https://github.com/anhtuan25121/19127615/actions/runs/47366415974), kiểm tra qua GitHub API).
- https://anhtuan25121.github.io/19127615/ trả HTTP 200 khi truy cập ẩn danh.

### T04 - 2026-12-04
- Tạo `src/config.py`, `src/data_loader.py`, `src/__init__.py`, `tests/test_data_loader.py`, `pytest.ini`; cài và pin `pyarrow==26.0.1`.
- `pytest`: 15 passed (fixture cục bộ, chặn mạng). `pip check` sạch. Clean build book `-W` exit 0.
- Chuẩn bị FULL thật: A = 4018 ngày; B = 18,160 ảnh hợp lệ, 10 lớp (chi tiết trong `docs/DATASETS.md`).
- Từ cache rỗng, hai phần được chạy bằng `--only timeseries` rồi `--only images`; lệnh mặc định (cả hai) chạy lại sau đó dùng cache, 4 giây, không tải lại.
- Kiểm tra độc lập: 18,160 file, 0 sai SHA-256, không còn file `.part`/`.corrupt`.
- `data/` bị Git bỏ qua. Chưa commit, chưa push; CI chưa chạy với `pyarrow` (đã xác nhận PyPI có wheel cp311 manylinux).

### T04 rà soát lại - 2026-12-04
- FULL mode giờ bắt buộc đủ 10 lớp đã duyệt; chạy lại trên cache: 18,160 ảnh hợp lệ, 0 lỗi, `downloaded_now: []`, `reused_extraction: true`.

### T10 - 2026-12-04 (yêu cầu A1; TECH3, TECH4, SUB6)
- Tạo `src/timeseries/eda.py`, `tests/test_timeseries_eda.py`, `book/timeseries/a1_eda.ipynb`; thêm vào `_toc.yml`.
- Kết quả thật: n = 4018; `T2M` mean 25.342, std 7.667, min 7.48, median 27.04, max 41.23 °C.
- max_lag = int(min(36.040, 803.6)) = 36. ACF significant 36/36 (lag 1: 0.987; lag 36: 0.702). PACF |phi| ≥ 0.1 ở lag 1, 2, 3.
- ACF dài: đáy lag 183 (-0.748), đỉnh lag 363 (0.845).
- Rolling 7/30/90 trailing: rolling std trung bình 1.222 / 2.010 / 3.730 °C.
- `pytest`: 21 passed. Notebook chạy trên kernel mới; book build `-W` exit 0; 9 hình; SHA-256 file gốc không đổi.
- Chưa commit/push; chương này chưa chạy trên CI.

### T11 - 2026-12-04 (yêu cầu A2; TECH3, TECH4)
- Tạo `src/timeseries/imputation.py`, `tests/test_imputation.py`, `book/timeseries/a2_imputation.ipynb`; thêm vào `_toc.yml`.
- MCAR: 201/4018 điểm (5.0025%), seed 42; 189 gap một ngày, 6 gap hai ngày; mọi phương pháp chấm đủ 201 điểm, còn thiếu 0.

| Phương pháp | MAE | RMSE | Q (h=10) | p |
|---|---:|---:|---:|---:|
| Linear | 0.6039 | 0.8105 | 2.46 | 0.991 |
| Cubic spline | 0.6019 | 0.8439 | 6.01 | 0.815 |
| Polynomial 3 | 0.6151 | 0.8652 | 5.39 | 0.864 |
| Polynomial 2 | 0.6915 | 0.9286 | 7.95 | 0.634 |
| Forward fill | 0.9338 | 1.2386 | 10.61 | 0.388 |

- Ljung-Box: không bác bỏ H0 ở cả 15 kiểm định (h = 5, 10, 20); không phải bằng chứng độc lập.
- Sensitivity 30 seed: RMSE trung bình Linear 0.823, Cubic spline 0.834, Poly3 0.853, Poly2 0.898, FFill 1.232; Linear đứng đầu 16/30 lần.
- `pytest`: 29 passed; book build `-W` exit 0; SHA-256 dữ liệu gốc không đổi; dùng cache.
- Chưa commit/push; chương A2 chưa chạy trên CI.

### T12 - 2026-12-05 (yêu cầu A3; kiểm định tính dừng và biến đổi)
- File: `src/timeseries/stationarity.py`, `tests/test_stationarity.py`, `book/timeseries/a3_stationarity.ipynb`, thêm vào `book/_toc.yml`.
- Chuỗi gốc `T2M` (n = 4018, đặc tả `c`): ADF -5.345 (p < 0.0001, 31 lag), KPSS 0.0366 (p > 0.10, bandwidth 39), PP -4.359 (p = 0.0003). Đặc tả `ct` cho cùng quyết định.
- Cả chuỗi gốc, diff 1, diff 2, log, Box-Cox (lambda = 1.2176, CI 95% [1.1173, 1.3185]), seasonal diff 365, log + diff 1, Box-Cox + diff 1 đều: bác bỏ unit root, KPSS không bác bỏ tính dừng.
- Test không phát hiện mùa vụ cố định: trung bình tháng giải thích 89.0% phương sai chuỗi gốc; chuỗi giả lập chỉ có mùa vụ cũng qua cả ba test.
- Đề xuất: diff 1 khi phân tích thống kê cần chuỗi gần dừng; không dùng log/Box-Cox; diff 2 có dấu hiệu over-differencing. Variance theo tháng vẫn không đều.
- Kiểm tra: pytest 44 passed; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công; file raw không đổi, dùng lại cache.

### T13 - 2026-12-05 (yêu cầu A4; phân rã chuỗi)
- File: `src/timeseries/decomposition.py`, `tests/test_decomposition.py`, `book/timeseries/a4_decomposition.ipynb`, thêm vào `book/_toc.yml`.
- Chu kỳ 365. STL: `seasonal=13`, `trend=619`, `low_pass=367`, `robust=True`. Tái dựng cả ba phương pháp lệch tối đa 7.1e-15.
- Trên 3654 ngày chung (2015-07-02 đến 2025-07-02), residual variance ratio: additive 0.0638, multiplicative 0.0640 (quy về °C), STL 0.0629. RMSE 1.938, 1.941, 1.925 °C.
- Residual còn tự tương quan mạnh (ACF lag 1 từ 0.81 đến 0.83; Ljung-Box p < 0.0001).
- Deseasonalized: ADF/PP bác bỏ unit root nhưng KPSS (bandwidth tự động) cũng bác bỏ tính dừng, quyết định phụ thuộc bandwidth. Detrended và residual qua cả ba test; detrended vẫn còn mùa vụ (month_r2 khoảng 0.9).
- Sửa chữ ở A3: đơn vị sai phân là đơn vị gốc, CI của Box-Cox là danh nghĩa, diff 1 cho Granger cần xét từng biến ở T17. Số liệu T12 không đổi.
- Kiểm tra: pytest 54 passed; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công (A1-A4); file raw không đổi.

### T14 - 2026-12-05 (yêu cầu A5; trích xuất đặc trưng)
- File: `src/timeseries/features.py`, `tests/test_features.py`, `book/timeseries/a5_features.ipynb`, thêm vào `book/_toc.yml`.
- Bài toán: cuối ngày t dự báo `T2M` ngày t+1. Đặc trưng ở hàng t chỉ dùng dữ liệu đến t; target `T2M.shift(-1)` giữ riêng.
- 20 đặc trưng: `day_of_week_sin/cos` (thứ Hai = 0, P = 7), `month_sin/cos` (tháng 1 = 0, P = 12), `is_holiday`, `T2M_{mean,std,min,max,skew}_{7,30,90}` (trailing, `min_periods` = cửa sổ, std ddof = 1, skew Fisher-Pearson hiệu chỉnh).
- Ngày lễ: `holidays` 0.110, `IN`/`DL`, loại `public`; 197 ngày trong 2015-2025. Lịch DL trùng lịch quốc gia ở giai đoạn này.
- Kích thước 4018 x 20; đủ giá trị từ 2015-03-31 (3929 hàng), còn 3928 hàng có target.
- Chống leakage: đổi dữ liệu sau 2020-06-30 không làm đổi ô nào đến ngày đó; prefix consistency trùng chính xác; centered window đối chứng bị phát hiện.
- File sinh ra: `data/processed/timeseries/features_t2m.parquet` (không commit), tạo lại bằng `python -m src.timeseries.features`.
- Kiểm tra: pytest 73 passed; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công (A1-A5); file raw không đổi.

### T15 - 2026-12-05 (yêu cầu A6; phát hiện dị thường)
- File: `src/timeseries/anomaly.py`, `tests/test_anomaly.py`, `book/timeseries/a6_anomaly.ipynb`, thêm vào `book/_toc.yml`.
- Z-score trên deseasonalized (`y - S` của STL, std ddof = 1, |z| > 3): 61/4018 ngày (1.52%), ngưỡng 19.262 và 31.420 °C.
- Isolation Forest trên cửa sổ trailing 7 ngày `T2M` gốc, gán ngày kết thúc (`n_estimators=100`, `contamination=0.01`, `random_state=42`): 41/4012 (1.02%), ngưỡng score 0.6096.
- STL residual với median/MAD, |M| > 3.5: 85/4018 (2.12%), MAD 1.0306 °C, ngưỡng residual -5.326 và 5.370 °C.
- Trên 4012 ngày chung: Jaccard Z-STL 0.698, Z-IF 0.109, IF-STL 0.096; 10 ngày cả ba cùng gắn cờ, 51 ngày hai phương pháp, 55 ngày một phương pháp.
- Isolation Forest chỉ gắn cờ ngày có `T2M` ngoài 15-35 °C; tập cờ nhạy với seed (Jaccard 0.61-0.71 so với seed 42).
- Không có nhãn thật: không báo cáo precision/recall. Không xóa hay thay quan sát. Kết quả hồi cứu, không dùng làm feature ở T16.
- Kiểm tra: pytest 86 passed; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công (A1-A6); file raw không đổi.

### T16 - 2026-12-05 (yêu cầu A7; dự báo t+1 bằng Random Forest)
- File: `src/timeseries/forecasting.py`, `tests/test_forecasting.py`, `book/timeseries/a7_forecasting.ipynb`, thêm vào `book/_toc.yml`.
- Origin = cuối ngày t, target = `T2M` ngày t+1. Chia theo target date: train 2015-01-02 đến 2022-09-12, validation 2022-09-13 đến 2024-05-06, test 2024-05-07 đến 2025-12-31. Sau warm-up 90 ngày: 2722 / 602 / 604 mẫu.
- PACF trên train (2812 quan sát, max lag 34): lag 1 = 0.987; ứng viên p = {1, 4, 6}; chọn p = 6 theo val RMSE.
- Đặc trưng: M1 lag; M2 + cyclical; M3 + rolling; M4 + `is_holiday`; M5 + phân rã causal. Chốt M2, `n_estimators=200`, `max_depth=None`, `min_samples_leaf=3`, `max_features=1.0`; fit chỉ trên train.
- Validation RMSE/MAE (°C): persistence 1.215/0.932; final 1.192/0.899 (tốt hơn 2.0% RMSE).
- Test RMSE/MAE (°C): persistence 1.098/0.818; M1 1.175/0.894; M2 1.161/0.880; M3 1.150/0.877; M4 1.160/0.886; M5 1.165/0.880; final 1.123/0.857 (kém persistence 2.3% RMSE).
- Kết luận: Random Forest không vượt persistence trên test; lựa chọn không được đổi sau khi xem test. Test đã được dùng, thử nghiệm sau này cần dữ liệu đánh giá mới hoặc phải ghi là hậu kiểm.
- Kiểm tra: pytest 98 passed; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công (A1-A7); file raw không đổi.

### T17 - 2026-12-05 (yêu cầu A8; Granger causality)
- File: `src/timeseries/granger.py`, `tests/test_granger.py`, `book/timeseries/a8_granger.ipynb`, thêm vào `book/_toc.yml`.
- Biến đổi theo từng biến (quy tắc chốt trước khi test): `T2M`, `T2M_MAX`, `RH2M` khử mùa vụ (3 harmonic) rồi diff 1; `T2M_MIN`, `PS`, `WS2M` khử mùa vụ; `PRECTOTCORR` log1p rồi khử mùa vụ. Không loại biến nào. Còn 4017 ngày liên tục.
- Lag chính 4 theo BIC của VAR 7 biến (AIC 11, HQIC 7). VAR ổn định; Portmanteau vẫn bác bỏ.
- Pairwise F test: 42/42 hợp lệ; 40 có ý nghĩa trước và sau BH, 37 sau Holm. Không có ý nghĩa sau BH: `RH2M` đến mưa, mưa đến `WS2M`. Ma trận: hàng là source, cột là target.
- Cả sáu biến Granger-cause `T2M` và ngược lại. Effect vào `T2M` lớn nhất: `T2M_MIN` (khoảng 11%); phần lớn effect chỉ vài phần trăm và phụ thuộc dạng biến đổi.
- Độ nhạy (thăm dò): lag 3/7/11/14 cho 37-40 cạnh; HC3 còn 38 cạnh.
- Conditional VAR (`T2M`, `RH2M`, `PS`, `WS2M`, mưa; BIC lag 3): cả bốn biến vẫn thêm thông tin cho `T2M` sau BH.
- Giới hạn: không phải nhân quả thực; variance theo mùa; mô hình tuyến tính; phân tích hồi cứu. Không đổi kết quả T16.
- Kiểm tra: pytest 107 passed; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công (A1-A8); file raw không đổi.

### Tóm tắt Part A (A1-A8)
| Yêu cầu | Chương | Kết quả chính |
|---|---|---|
| A1 EDA | `a1_eda` | 4018 ngày, không thiếu; mùa vụ năm mạnh |
| A2 Imputation | `a2_imputation` | Che 5%, so 5 phương pháp; Linear là lựa chọn đơn giản và ổn định |
| A3 Stationarity | `a3_stationarity` | ADF/KPSS/PP không phát hiện mùa vụ cố định; đề xuất diff 1 |
| A4 Decomposition | `a4_decomposition` | Residual variance ratio 0.063-0.064; chọn STL để mô tả |
| A5 Features | `a5_features` | 20 đặc trưng, kiểm tra leakage đạt |
| A6 Anomaly | `a6_anomaly` | Z-score 61, Isolation Forest 41, STL residual 85 ngày; không có nhãn thật |
| A7 Forecasting | `a7_forecasting` | Random Forest không vượt persistence trên test (RMSE 1.123 so với 1.098 °C) |
| A8 Granger | `a8_granger` | 40/42 quan hệ có ý nghĩa sau BH, effect phần lớn nhỏ |

### T20 - 2026-12-05 (yêu cầu B1; EDA ảnh và pHash)
- File: `src/image/__init__.py`, `src/image/eda.py`, `tests/test_image_eda.py`, `book/image/b1_eda.ipynb`; `book/_toc.yml` chia hai part (đường dẫn A1-A8 không đổi).
- FULL: 18,160 ảnh hợp lệ, 0 lỗi, 256×256 RGB, 10 lớp; 6749 ảnh không có nhóm lá tin cậy; 2854 nhóm lá. Manifest và ảnh T04 không đổi.
- Imbalance ratio 14.36 (5357 / 373), vượt ngưỡng 3.
- Histogram mọi pixel: mean R/G/B = 114.7 / 118.7 / 102.1. KDE: 10 pixel mỗi ảnh (181,600 mỗi kênh, seed 42), bandwidth Scott 3.7-4.5; TV distance so với histogram đầy đủ khoảng 0.013.
- Cường độ `0.299R+0.587G+0.114B`, std population: mean theo lớp 104.9-130.9; eta² khoảng 0.15.
- Trùng tuyệt đối: 14 nhóm, 28 ảnh, 14 ảnh dư (0.077%); không khác lớp.
- pHash 64 bit: mọi hash có 32 bit 1 nên khoảng cách luôn chẵn. Số cặp ở ngưỡng 2/5/8: 22 / 66 / 2133; cặp khác lớp 0 / 4 / 929.
- pHash chỉ tìm được 1 trên 17,109 cặp cùng lá ở d≤5: không thay được `leaf_id`.
- Nhóm (leaf_id tin cậy + pixel + pHash d≤5): 9538 nhóm, lớn nhất 8; 4 nhóm khác lớp (26 ảnh, false positive theo quan sát). Giữ 18,146 ảnh, đủ 10 lớp.
- Đánh giá bằng mắt trên mẫu do công cụ AI thực hiện khi viết notebook; sinh viên cần xem lại trước khi vấn đáp.
- Thời gian: đọc và tính 18,160 ảnh khoảng 35 s (đã có OS cache) đến 165 s (file vừa trích); trích từ parquet 21 s; tìm cặp và nhóm 2 s; notebook với cache khoảng 20 s; RAM đỉnh khoảng 0.8 GB; artifact 13 MB.
- Kiểm tra: pytest 120 passed; pip check sạch; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công (A1-A8, B1); dựng lại từ đầu vào thư mục tạm cho manifest, hash, histogram giống hệt.
- CI: workflow không đổi; runner sạch sẽ tải khoảng 855 MB từ Hugging Face trong notebook. Chưa chạy thử trên CI.

### T21 - 2026-12-05 (yêu cầu B2; split và baseline)
*Split và số liệu trong mục này là bản tạm, chưa commit, đã được thay bởi T21B bên dưới.*
- File: `src/image/split.py`, `src/image/baseline.py`, `tests/test_image_split.py`, `tests/test_image_baseline.py`, `book/image/b2_baseline.ipynb`; `src/config.py` thêm leaf map; B2 vào `book/_toc.yml`.
- Artifact B1 tính lại khớp file đã lưu: 18,146 ảnh giữ lại, 9,538 nhóm, lớn nhất 8, 4 nhóm khác lớp.
- Số `Leaf <n>` trong tên file: không có tài liệu; ở `UF.GRC_BS_Lab` là số thứ tự ảnh (0/558 cặp cùng lá có cùng số); không có tham chiếu cho `GHLB*`, `GH_HL`. **Không dùng.** Tuy vậy ảnh cùng khóa ở `GH_HL`/`GHLB2` rất giống nhau (69%/38% cặp pHash d≤16), nên rủi ro leakage là có thật: 94 ảnh val (3.45%) và 101 ảnh test (3.71%) có khóa trùng ảnh train.
- 6,735 ảnh giữ lại (37.12%) không có nhóm lá được xác minh.
- Split: `StratifiedGroupKFold(20, shuffle, seed 42)`, 3 fold test, 3 fold val, 14 fold train. Train/val/test = 12,699 / 2,725 / 2,722 ảnh; 6,681 / 1,430 / 1,427 nhóm; lệch tỷ lệ lớp tối đa 0.21 điểm phần trăm; mọi chỉ số chồng lấn bằng 0.
- Manifest: `data/processed/image/split/split_manifest.csv`, SHA-256 `56ecac1b37a0233ee02e50b05fee5e50399b564735c18ae84663bc83049f591f` (ghi trong `split.py`).
- Đặc trưng tham chiếu: 32×32 RGB (BOX), /255, 3072 số float32. LogisticRegression: C=1.0, lbfgs, tol 1e-4, max_iter 5000, class_weight None; hội tụ sau 992 vòng.
- Đa số: val 0.2947 / 0.0455 / 0.1000; test 0.2954 / 0.0456 / 0.1000 (accuracy / macro F1 / balanced accuracy).
- Logistic: val 0.7725 / 0.7226 / 0.7215; test 0.7528 / 0.6968 / 0.6913; train accuracy 0.9416 (overfit).
- Lớp kém nhất Early blight (F1 0.49 val, 0.41 test); tốt nhất Yellow Leaf Curl Virus (0.91).
- Quy trình ablation: `src/image/baseline.py` (`evaluate`, `select_by_validation`); chọn theo macro F1 validation.
- Thời gian/bộ nhớ: bảng B1 4 s, đặc trưng 10 s, fit khoảng 40 s, notebook khoảng 1.5 phút, RAM đỉnh khoảng 0.65 GB.
- Kiểm tra: pytest 136 passed; pip check sạch; notebook chạy trong kernel mới; `jupyter-book build book -W --keep-going` thành công; split tạo lại giống hệt.
- CI của T20 (commit `c99f85e`) đã chạy thành công (khoảng 3 phút). CI của T21 chưa chạy.

### T21B - 2026-12-05 (chốt cách gộp nhóm trước khi đóng băng split)
- Thêm **nhóm phòng ngừa** từ số `Leaf <n>` cho namespace `GH_HL`, `GHLB` (gồm `GHLB_PS`), `GHLB2`, `GHLB2ES`; chỉ cho ảnh không có `leaf_id` tin cậy. Không dùng `UF.GRC_BS_Lab`. Đây **không** phải mã lá đã xác minh.
- 1,565 ảnh có khóa (981 Late blight, 584 healthy), 1,061 khóa; 317 nhóm mới gộp từ 814 nhóm cũ. Nhóm: 9,538 → 9,041; lớn nhất 8 → 30 (một khóa `GHLB`, chuỗi ảnh nhiều ngày); nhóm khác lớp 4 → 6.
- Vẫn còn 6,735 ảnh (37.12%) không có danh tính lá xác minh, trong đó 5,170 ảnh không có thông tin lá nào.
- Khả thi theo metadata và cân bằng (không dùng điểm phân loại): nhóm lớn nhất 30 ≤ 50, đủ lớp ở ba tập, lệch tỷ lệ lớp 0.19 điểm phần trăm, lệch tỷ lệ tập 0.005 điểm phần trăm. **Đã áp dụng.**
- Split mới: 12,703 / 2,722 / 2,721 ảnh; 6,341 / 1,357 / 1,343 nhóm; mọi chỉ số chồng lấn bằng 0 (gồm khóa tên file).
- SHA-256 mới `e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3`; thay `56ecac1b37a0233ee02e50b05fee5e50399b564735c18ae84663bc83049f591f`.
- Lý do thay: lo ngại leakage từ metadata, không phải hiệu năng. Kết quả test của split tạm **đã được xem**, nên split mới không phải holdout ngoài hoàn toàn độc lập.
- Baseline cùng cấu hình (val; test): đa số 0.2954 / 0.0456 / 0.1000; 0.2955 / 0.0456 / 0.1000. Logistic 0.7329 / 0.6663 / 0.6580; 0.7593 / 0.7024 / 0.6942 (accuracy / macro F1 / balanced accuracy). Train accuracy 0.9436; hội tụ sau 1109 vòng.
- Lớp kém nhất Early blight (F1 0.34 val, 0.45 test); tốt nhất Yellow Leaf Curl Virus (0.91 val).
- Fit khoảng 38-45 s (một lần đo 178 s khi máy bận); notebook khoảng 2.5 phút.
- Kiểm tra: pytest 140 passed; pip check sạch; B2 chạy trong kernel mới; build `-W --keep-going` sạch thành công; tạo lại split từ thư mục rỗng cho đúng checksum; dữ liệu gốc không đổi. CI chưa chạy.

### T22 - 2026-12-05 (yêu cầu B3; resize và ablation)
- File: `src/image/resize.py`, `tests/test_image_resize.py`, `book/image/b3_resize.ipynb`; `src/image/baseline.py` thêm `take_rows` (view thay cho bản sao) và dung sai cho `select_by_validation`.
- Split chính thức, SHA-256 `e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3`: đã kiểm tra, không đổi.
- Chất lượng: BOX xuống s×s, BICUBIC lên 256×256, so với ảnh gốc; cả 18,146 ảnh. SSIM (skimage, cửa sổ 7×7, `data_range=255`, trung bình 3 kênh), PSNR = 10 log10(255²/MSE).
- SSIM trung bình / trung vị / std: 32: 0.4419 / 0.4131 / 0.1897; 64: 0.5562 / 0.5330 / 0.1920; 128: 0.7190 / 0.7078 / 0.1541.
- PSNR dB trung bình / trung vị / std: 32: 24.30 / 24.18 / 3.76; 64: 26.21 / 25.46 / 4.71; 128: 28.65 / 27.15 / 6.03. Không có giá trị vô hạn.
- Phân loại, val (accuracy / macro F1 / balanced): R32 0.7329 / 0.6663 / 0.6580; R64 0.7241 / 0.6517 / 0.6420; R128 0.6888 / 0.6131 / 0.6016.
- Phân loại, test (mô tả, chốt khuyến nghị trước khi tính): R32 0.7593 / 0.7024 / 0.6942; R64 0.7325 / 0.6725 / 0.6619; R128 0.6975 / 0.6366 / 0.6256.
- R32 khớp T21B (lệch dưới 0.0001). Hội tụ: 1109 / 1842 / 596 vòng, không warning, max |gradient| ≤ 1e-4.
- Tài nguyên (12 luồng): fit (hai lần chạy) 38-40 / 214-269 / 270-334 s; ma trận train+val 190 / 758 / 3,033 MB; đỉnh RAM 419 / 1,063 / 3,643 MB; SSIM+PSNR khoảng 106 s mỗi kích thước (8 tiến trình). Không ghi cache hay ảnh ra đĩa.
- Khuyến nghị (theo validation): giữ 32×32; sinh viên xem lại. Pipeline tham chiếu cho T23-T27 vẫn là baseline T21B.
- Sự cố: một lần chạy bị timeout vì máy vào Modern Standby giữa chừng; chạy lại với yêu cầu giữ máy thức thì đạt.
- Kiểm tra: pytest 155 passed; pip check sạch; strict build sạch `-W --keep-going` thành công (tổng 1322 s, B3 971 s); A1-A8 và B1-B3 chạy được; dữ liệu gốc và checksum split không đổi. Sau build chỉ sửa một câu Markdown trong B3 (ô code giống hệt). CI chưa chạy.

### T23 - 2026-12-05 (yêu cầu B4 và giao thức ablation B2)
- File: `src/image/color_spaces.py`, `tests/test_image_color_spaces.py`, `book/image/b4_color_spaces.ipynb`; không sửa `baseline.py`, `resize.py`, `split.py`.
- Split SHA-256 `e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3`: đã kiểm tra, không đổi; 12,703 / 2,722 / 2,721.
- Thứ tự: RGB 256 → BOX 32 → /255 → đổi màu → scaling cố định → trải phẳng (HWC). RGB, HSV, LAB 3072 đặc trưng; GRAY 1024. LAB: L*/100, (a*+128)/255, (b*+128)/255; sRGB, D65, 2°. Miền thực tế trên train: a* [-46.3, 28.4], b* [-37.8, 79.9]; không giá trị nào sau scaling ngoài [0,1].
- PCA randomized k=50, seed 42, fit trên 12,703 ảnh train. Tỷ lệ tích lũy: RGB 0.7993, GRAY 0.8226, HSV 0.7458, LAB 0.7791; lệch so `covariance_eigh` ≤ 0.00009. Phần phương sai theo kênh: LAB L* 86.0%; HSV H 65.1%.
- Phân loại, val (accuracy / macro F1 / balanced): RGB 0.7329 / 0.6663 / 0.6580; GRAY 0.4614 / 0.3511 / 0.3407; HSV 0.7157 / 0.6289 / 0.6247; LAB 0.7432 / 0.6742 / 0.6653.
- Phân loại, test (mô tả, chốt khuyến nghị trước khi tính): RGB 0.7593 / 0.7024 / 0.6942; GRAY 0.4770 / 0.3701 / 0.3591; HSV 0.7277 / 0.6598 / 0.6565; LAB 0.7681 / 0.7120 / 0.7031.
- RGB khớp T21B (lệch dưới 0.0001). Hội tụ: 1109 / 904 / 1513 / 2413 vòng (RGB, GRAY, HSV, LAB), không warning, max |gradient| < 1e-4.
- Tài nguyên (chạy riêng): fit 33.8 / 11.6 / 43.5 / 80.5 s; PCA 0.2-0.4 s; ma trận train+val 190 / 63 / 190 / 190 MB; đỉnh tiến trình 276-450 MB (phân loại), 355-673 MB (PCA).
- Kết luận (sinh viên duyệt): LAB cho B4; pipeline tham chiếu cho T24-T27 vẫn là RGB 32×32 T21B.
- Kiểm tra: pytest 171 passed; pip check sạch; B4 chạy trong kernel mới (306 s); strict build sạch `-W --keep-going` thành công (tổng 1547 s; B4 305 s, B3 982 s); 12 notebook không có output lỗi hay stderr; 13 mục TOC đủ; B2, B3 giữ nguyên số liệu. Sau build chỉ sửa một dòng Markdown ở kết luận B4 (ô code giống hệt). CI chưa chạy.
- Giới hạn: chênh LAB - RGB nhỏ (0.79 điểm % macro F1 val), một split, không có khoảng tin cậy; kết quả phụ thuộc quy ước scaling; test đã xem từ trước; D05 và license dataset còn mở.

### T24 - 2026-12-05 (yêu cầu B5 và giao thức ablation B2)
- File: `src/image/normalization.py`, `tests/test_image_normalization.py`, `book/image/b5_normalization.ipynb`; không sửa module cũ.
- Split SHA-256 `e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3`: đã kiểm tra, không đổi; 12,703 / 2,722 / 2,721.
- N0 x/255; N1 Min-Max [0,1]; N2 Min-Max [-1,1]; N3 Z-score global; N4 Z-score theo kênh. Đầu vào uint8 RGB 32×32 BOX; thống kê chỉ từ train, ddof=0, không clip, mẫu số 0 thay bằng 1.
- Train: min 0, max 255, mean 112.2422, std 42.8485; R/G/B mean 115.1330 / 119.0823 / 102.5111, std 42.5083 / 36.5203 / 47.0899; max kênh 255 / 254 / 253.
- N0 và N1 giống hệt từng bit trên train; N1 dùng lại kết quả N0.
- Phân phối train sau chuẩn hóa (min, max, mean, std): N0 0, 1, 0.4402, 0.1680; N2 -1, 1, -0.1197, 0.3361; N3 -2.6195, 3.3317, 0, 1; N4 -3.2607, 3.6943, 0, 1. Validation: N3 mean -0.0119, std 1.0060; N4 mean -0.0121, std 1.0067. Không có giá trị ngoài miền Min-Max, không có giá trị non-finite.
- KS: 4 vị trí mỗi ảnh train, 50,812 vị trí, 152,436 giá trị, seed 42. Raw so chuẩn hóa: D 0.9980-0.9985, 20/20 bác bỏ (kể cả Holm), p dưới 2.2e-308. N0/N1: D=0, p=1. N0 so N2 / N3 / N4 (global): D 0.7322 / 0.4567 / 0.4672. N3 so N4: D global 0.0169 (R 0.0303, G 0.0847, B 0.0886).
- Độ nhạy N3 so N4 (n = 100 / 1,000 / 10,000 / 152,436): D 0.060 / 0.029 / 0.0202 / 0.0169; p 0.989 / 0.783 / 0.0333 / 2.7e-19. Đảo phép biến đổi khôi phục mọi pixel (sai số tối đa 1.5e-5; D=0 sau làm tròn, 0.0067-0.0107 nếu không làm tròn). p-value chỉ mô tả (rời rạc, trùng giá trị, tương quan, ghép cặp).
- Val (accuracy / macro F1 / balanced): N0=N1 0.7329 / 0.6663 / 0.6580; N2 0.7138 / 0.6425 / 0.6362; N3 0.6947 / 0.6197 / 0.6146; N4 0.6888 / 0.6067 / 0.6010.
- Test (mô tả, chốt trước khi tính): N0=N1 0.7593 / 0.7024 / 0.6942; N2 0.7380 / 0.6771 / 0.6722; N3 0.7111 / 0.6505 / 0.6461; N4 0.7078 / 0.6466 / 0.6450.
- N0 khớp T21B (lệch dưới 0.0001). Hội tụ 1109 / 495 / 978 / 1079 vòng (N0, N2, N3, N4), không warning. Train accuracy 0.9436 / 0.9861 / 0.9998 / 0.9998.
- Điều chuẩn hiệu dụng so N0 (C=1 cố định): N2 4; N3 ≈ 35.4; N4 ≈ 36.0 / 48.8 / 29.3. Khác biệt kết quả không thể quy cho thông tin đầu vào.
- Khuyến nghị (theo validation): giữ N0; pipeline tham chiếu cho T25-T27 không đổi.
- Tài nguyên (chạy riêng): thống kê 0.16 s; transform dưới 0.3 s; KS 1.8 s; fit 37.9 / 32.9 / 34.9 / 31.0 s; ma trận float32 190 MB; đỉnh tiến trình khoảng 467 MB; B5 248 s.
- Kiểm tra: pytest 197 passed; pip check sạch; strict build sạch `-W --keep-going` thành công (tổng 2109 s; B5 231 s, B3 1012 s, B4 428 s); 13 notebook không có output lỗi hay stderr; 14 mục TOC đủ; B2-B4 giữ nguyên số liệu; ô code B5 giống hệt bản build. CI chưa chạy.

### T25 - 2026-12-05 (yêu cầu B6 và giao thức ablation B2)
- File: `src/image/augmentation.py`, `tests/test_image_augmentation.py`, `book/image/b6_augmentation.ipynb`; không sửa module cũ.
- Split SHA-256 `e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3`: đã kiểm tra, không đổi; 12,703 / 2,722 / 2,721.
- Sáu họ: lật ngang, lật dọc, xoay ±5-15° (đệm reflect, bilinear), crop 85-95% rồi resize bilinear, nhiễu Gaussian σ 3-8, sáng và tương phản 1±0.05-0.15. Augment ở 256×256, sau đó BOX 32 và /255.
- Seed từ SHA-256 của (42, mục đích, image_id). 12,703 ảnh augment (một mỗi ảnh train): hflip 2,118, năm họ còn lại 2,117; 0 nguồn ngoài train; tổng train 25,406. Không ghi ảnh ra đĩa.
- Phân phối lớp: mỗi lớp gấp đôi, tỷ lệ không đổi; tỷ số lớn nhất / nhỏ nhất 14.419 trước và sau.
- RMSE trung vị tại 32×32 (mức uint8): vflip 41.5, hflip 38.2, crop 24.8, rotate 20.3, sáng - tương phản 12.4, noise 0.79 (5.4 tại 256). Nhiễu gần như mất sau BOX.
- t-SNE: 1,000 + 1,000 điểm; PCA 50 fit trên 12,703 ảnh train gốc (0.7993); perplexity 30, init pca, seed 42; KL 1.3752, 999 vòng, trustworthiness 0.938. Tỷ lệ láng giềng thuộc nửa còn lại: 0.487 (gốc), 0.490 (augment); vflip 0.405.
- Láng giềng trong PCA 50: purity 0.632 (gốc) và 0.558 (augment), ngẫu nhiên 0.150; vflip 0.622 → 0.397. Bản augment gần nguồn hơn mọi ảnh gốc khác: noise 100%, rotate 96%, sáng - tương phản 83%, crop 69%, hflip 7%, vflip 2%.
- Val (accuracy / macro F1 / balanced): M0 0.7329 / 0.6663 / 0.6580; M1 0.7359 / 0.6698 / 0.6644; Mdup 0.7245 / 0.6547 / 0.6458.
- Test (mô tả, chốt trước khi tính): M0 0.7593 / 0.7024 / 0.6942; M1 0.7530 / 0.6993 / 0.6940; Mdup 0.7468 / 0.6890 / 0.6809.
- M0 khớp T21B (lệch dưới 0.0001). Hội tụ 1109 / 1138 / 1002 vòng, không warning. Train accuracy 0.944 / 0.896 (gốc 0.914, augment 0.879) / 0.967.
- Mdup tương đương M0 với C=2 (mục tiêu của scikit-learn 1.9.1 là mean loss + ||W||²/(2Cn)); M1 - Mdup = +1.50 điểm % macro F1 val, +1.03 test.
- Khuyến nghị (theo validation, quy tắc hòa 0.005): M0, không augment; pipeline tham chiếu không đổi.
- Tài nguyên (chạy riêng): tạo cặp ảnh 89 s (augment 19 s); PCA 0.5 s; t-SNE 3.1 s; fit 43 / 95 / 69 s; ma trận train+val 190 / 346 / 346 MB; đỉnh tiến trình fit 422 / 617 / 595 MB, notebook 1.0 GB; B6 399 s.
- Kiểm tra: pytest 220 passed; pip check sạch; strict build sạch `-W --keep-going` thành công (tổng 2139 s; B6 318 s, B3 1009 s); 14 notebook không có output lỗi hay stderr; 15 mục TOC đủ; B2-B5 giữ nguyên số liệu; số B6 trong bản build trùng lần chạy riêng. CI chưa chạy.

### T26 - 2026-12-05
- Mới: `src/image/pca.py`, `tests/test_image_pca.py`, `book/image/b7_pca.ipynb`; B7 thêm vào TOC, README, index. Không sửa module cũ. Quyết định D74-D77. Yêu cầu B7 và ablation theo giao thức B2.
- Split checksum khớp; PCA đầy đủ (3072 thành phần, covariance_eigh, float64, không whitening) fit trên 12,703 ảnh train; chiếu đủ 18,146 ảnh.
- Phổ: không có eigenvalue âm (nhỏ nhất 2.5e-7), hạng số học 3072; CEVR k=50 = 0.799310 (T23: 0.799257). k90=160, k95=349, k99=928 (giảm 94.8%, 88.6%, 69.8%).
- Tái dựng train, RMSE mức uint8 tại k=2/10/50/160/349/928: 31.4 / 23.0 / 16.7 / 11.8 / 8.3 / 3.7.
- t-SNE 2,000 ảnh train: KL 1.631, 999 vòng; trustworthiness 0.950 (PCA 2D: 0.778). Purity k=10: PCA 2D 0.237, pixel 0.473, t-SNE 0.499, PCA 50D 0.516, ngẫu nhiên 0.149.
- Validation acc / macro F1 / balanced: P0 .7329/.6663/.6580; P50 .6686/.5902/.5875; P90 .7403/.6754/.6715; P95 .7428/.6756/.6714; P99 .7373/.6719/.6653.
- Test (mô tả): P0 .7593/.7024/.6942; P50 .6806/.5986/.5939; P90 .7453/.6918/.6827; P95 .7596/.7081/.7011; P99 .7552/.6970/.6870.
- Khuyến nghị trong B7: P90 (chốt theo validation, sinh viên đã chấp thuận). Tham chiếu T27 vẫn là RGB 32×32 /255, không PCA, không augment.
- Thăm dò: 146 ảnh góc gần đen đều là Late blight (5.0% / 8.1% / 20.0% số Late blight ở train / val / test); ảnh hưởng lên chỉ số chưa đo.
- Thời gian (bản build): fit P0 67.7 s, P90 1.9 s (nhanh 36 lần); toàn pipeline 83.9 s so với 23.1 s (nhanh 3.6 lần). Đỉnh bộ nhớ notebook 1.2 GB, mỗi tiến trình fit 0.43-0.55 GB. Cả năm cấu hình hội tụ, không warning.
- Kiểm tra: 233 test đạt; `pip check` sạch; B7 chạy kernel mới (251 s); strict build thành công, 3434 s (B7 301 s, B3 1118 s, B4 587 s, B6 591 s), 15 notebook không lỗi/stderr, 16 mục TOC đủ; B2-B6 chỉ khác thời gian, bộ nhớ; B7 khớp lần chạy kernel mới; raw và split không đổi.
- Lần build đầu bị dừng (`[killed]`) khi phiên làm việc kết thúc, không phải lỗi notebook; đã chạy lại từ đầu.
- Còn mở: CI chưa chạy (build cục bộ khoảng 57 phút ở lần này, dao động theo máy); D05; license dataset.

### T27 - 2026-12-05 (yêu cầu B8 và giao thức ablation B2)
- Mới: `src/image/edges.py`, `tests/test_image_edges.py`, `book/image/b8_edges.ipynb`; B8 thêm vào TOC, README, index. Không sửa module cũ. Quyết định D78-D81.
- Split checksum khớp; xử lý đủ 18,146 ảnh. rgb2gray ở 256×256; occupancy 32×32 = tỷ lệ pixel cạnh mỗi khối 8×8 (khớp tuyệt đối với edge density).
- Cấu hình: S1/S2/P1/P2 ngưỡng quantile train .85/.95 = 0.086832/0.142350/0.083309/0.136865; C1 σ=1, C2 σ=2, ngưỡng 0.1/0.2.
- Density trung bình train S1/S2/P1/P2/C1/C2: .1500/.0498/.1498/.0500/.1514/.0437.
- ANOVA (df 9, 12693) F: 1041/1010/1015/989/826/313; p và p Holm < 2.2e-308. η²: .425/.417/.418/.412/.369/.182; ω²: .424/.417/.418/.412/.369/.181.
- Giả định bị vi phạm: ICC(1) trong nhóm .85-.92; Brown-Forsythe bác bỏ, tỷ số phương sai 12.5-169; phần dư S/P không chuẩn. Welch, Kruskal-Wallis, một ảnh mỗi (nhóm, lớp) (6,347 ảnh; η² .23-.47) cùng kết luận bác bỏ.
- Nền đen: 66 ảnh Late blight train có density thấp hơn rõ; bỏ chúng gần như không đổi ANOVA. Vành ngoài (thăm dò, hậu nghiệm): η² .433/.377/.428/.369/.382/.154, gần bằng cả ảnh; nền có thể gây nhiễu.
- Validation acc/macro F1/balanced: E0 .7329/.6663/.6580; E1 .4596/.3567/.3533; E2 .4802/.3574/.3498; E3 .4570/.3573/.3537; E4 .4827/.3627/.3553; E5 .4401/.3494/.3445; E6 .4805/.3759/.3662; E7 .7766/.7173/.7135.
- Test (mô tả): E0 .7593/.7024/.6942; E1 .4590/.3660/.3570; E2 .4936/.3909/.3757; E3 .4517/.3570/.3496; E4 .4917/.3881/.3742; E5 .4384/.3360/.3318; E6 .4719/.3789/.3674; E7 .7898/.7381/.7328.
- Khuyến nghị trong B8: E7 (sinh viên đã chấp thuận); baseline T21B giữ làm mốc so sánh. Chưa chứng minh mức tăng đến từ triệu chứng bệnh.
- Tài nguyên: trích cạnh khoảng 80 s (12 luồng); fit E1-E6 7-22 s, E0 45-82 s, E7 57-77 s; đỉnh tiến trình fit 0.64 GB, notebook 0.6-0.7 GB; tất cả hội tụ, không warning.
- Kiểm tra: 253 test đạt; `pip check` sạch; B8 chạy kernel mới (343 s); strict build thành công, 3562 s (B8 486 s, B3 1149 s), 16 notebook không lỗi/stderr, 17 mục TOC đủ; B2-B7 không đổi số liệu; B8 khớp lần chạy riêng; raw và split không đổi.
- Sau strict build chỉ sửa Markdown của B8 (kết luận và một câu về thời gian) và docs; code cell trùng bản đã build, không build lại.
- Mọi kỹ thuật thực nghiệm của Part A (A1-A8) và Part B (B1-B8) đã được cài đặt. T30-T33 chưa làm.
- Còn mở: CI chưa chạy (build cục bộ khoảng 59 phút); D05; license dataset.

### Hotfix T26 - 2026-12-05 (lỗi B7 trên GitHub Actions, run 18)
- Run 18 (`67dac60`) trượt ở bước "Build book": chỉ B7 báo `CellExecutionError`. **Chưa khôi phục được traceback gốc**: run không có artifact, tải log cần quyền admin, máy không có `gh`.
- Lỗi đã chứng minh: B7 (và B8) so baseline bằng `atol=1e-3`. Trên CI Linux cùng phép fit cho validation .7307/.6633/.6552 (924 vòng) so với .7329/.6663/.6580 (1109 vòng) trên Windows, lệch tới .0030 (đọc từ các trang B2-B6 đã xuất bản, build ở run 17); các assert đó chắc chắn trượt nếu chạy tới.
- **Chưa xác nhận** đây là lỗi đã dừng run 18: thời gian còn lại cho B7 (ước lượng từ tổng thời gian bước build) sát mức cần để chạy tới ô đó, không đủ để kết luận. Chưa có môi trường Linux để tái hiện (không có WSL distro/Docker).
- Sửa: `bl.check_reproduction` + `REPRODUCTION_TOLERANCE = 0.005` (D82) ở B7 và B8; nhãn "kết quả tham chiếu trên Windows" trong B7/B8; 3 test hồi quy dùng số Linux đã đo. Không đổi tham số classifier, split, dữ liệu hay phương pháp.
- Workflow: khi build lỗi thì in `reports/**/*.err.log` và upload riêng các file đó (artifact `notebook-error-reports`, 14 ngày). Giữ `-W --keep-going`, không `continue-on-error`; build lỗi thì không deploy.
- Kiểm tra: 256 test đạt; `pip check` sạch; B7 (331 s) và B8 (551 s) chạy kernel mới trên toàn bộ dữ liệu, không lỗi; chỉ số của 13 cấu hình khớp bảng Windows ở 4 chữ số; khuyến nghị vẫn P90 và E7 (Canny C2); split checksum khớp; 7 file `data/raw` không đổi. Không chạy lại build toàn bộ.
- **CI chưa được xác nhận đã sửa**: cần một run mới đạt. Run 19 (`4b3f6d5`, code cũ) còn đang build lúc 14:13 UTC.

### T30 - 2026-12-05 (TECH5; báo cáo tổng hợp)
- Mới: `book/report/report.md` (bảng định lượng A1-A8, B1-B8, thảo luận chéo, hạn chế, độ phủ yêu cầu); thêm vào TOC, index, README. Không đổi code thí nghiệm, không chạy lại thí nghiệm.
- Nguồn số: nhật ký và notebook đã kiểm chứng (Windows); các trang xuất bản bởi run 17 (CI Linux) cho A2-A4, A6-A8, B2-B6. Các số Part A đã đối chiếu thì khớp.
- **Khác biệt nền tảng ở B6**: Windows chọn M0 (M1 - M0 = +.0035), CI Linux chọn M1 (+.0066, vượt dung sai .005). Báo cáo nêu rõ, không ép; phần chữ chương B6 vẫn theo Windows.
- Kiểm tra: build thử `-W --keep-going` trong thư mục tạm với tắt thực thi notebook (TOC, link, cú pháp). Không build toàn bộ.
- **Chờ xác nhận**: run 20 (`8b4ef17`) đang chạy lúc 14:26 UTC; B7, B8 chưa được xác nhận trên Linux; báo cáo chưa được deploy.

## Câu hỏi bên ngoài còn mở
1. Giảng viên có chấp nhận thư viện ngoài danh sách đề bài không (D05)?
2. License PlantVillage: mirror khai CC0-1.0, `mohanty/PlantVillage` khai CC BY-SA 3.0; chưa được giải quyết (dự án đang áp dụng CC BY-SA 3.0).

## Việc chuyển sang task sau
- T10 trở đi: notebook dùng dữ liệu sẽ khiến CI phải tải dữ liệu (force execution); cần quyết định trước khi đưa notebook ảnh vào `_toc.yml` (855 MB mỗi lần build).
- CI: B3 có ô fit khoảng 290 s trên máy 12 luồng; runner chậm hơn có thể sát giới hạn 600 s. Cần kiểm tra ở lần push đầu của T22; nếu vượt thì cần duyệt phương án trước khi đổi.
- CI: B4 thêm khoảng 5 phút; strict build trên máy phát triển hiện khoảng 26 phút.
- CI: sau T24 strict build trên máy phát triển mất khoảng 35 phút (thời gian từng chương dao động theo tải máy); workflow không đặt `timeout-minutes`, rủi ro chính vẫn là giới hạn 600 s mỗi ô.
- Split đã chốt ở T21B (D57-D59); không đổi nữa trong T22-T27. Báo cáo phải nêu khóa tên file chưa được xác minh.
- CI: kiểm tra checksum split (`e1389088...`) và thời gian fit trên Linux ở lần push đầu của T21/T21B.
- CI: số trong phần chữ của B2-B6 cũng đo trên Windows, trang Linux in số hơi khác; mới gắn nhãn tham chiếu ở B7/B8, báo cáo T30 cần nêu rõ.

## Task tiếp theo
T31-T33; chưa bắt đầu. Trước đó: xác nhận run CI và deploy.
