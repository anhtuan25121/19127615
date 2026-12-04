# Progress

## Trạng thái hiện tại
T00-T04, T10-T17, T20 hoàn thành (T01 về kỹ thuật). Đã có chương A1 (EDA), A2 (imputation), A3 (stationarity), A4 (decomposition), A5 (features), A6 (anomaly), A7 (forecasting), A8 (Granger) và B1 (EDA ảnh).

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

## Câu hỏi bên ngoài còn mở
1. Giảng viên có chấp nhận thư viện ngoài danh sách đề bài không (D05)?

## Việc chuyển sang task sau
- T10 trở đi: notebook dùng dữ liệu sẽ khiến CI phải tải dữ liệu (force execution); cần quyết định trước khi đưa notebook ảnh vào `_toc.yml` (855 MB mỗi lần build).
- T21: split theo `group_id` trong `related_groups.csv`, chỉ lấy ảnh `keep`; `Target_Spot`, `Tomato_mosaic_virus` gần như không được bảo vệ khỏi leakage.
- T21: quyết định có dùng số `Leaf <n>` trong tên file (1577 ảnh) để gộp nhóm hay không; cần kiểm chứng trước.
- CI: theo dõi lần build đầu có notebook ảnh (tải 855 MB).

## Task tiếp theo
T21 Split và baseline ablation (B2).
