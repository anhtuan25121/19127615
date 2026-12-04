# Datasets — lựa chọn đã duyệt và so sánh (T02)

Ngày kiểm tra: 2026-12-04. **Trạng thái: đã được sinh viên phê duyệt (2026-12-04).** Cấu hình chốt nằm ở mục "Dataset đã chốt"; các bảng so sánh bên dưới giữ làm căn cứ lựa chọn.

## Cách kiểm tra và nhãn bằng chứng
Chưa tải trọn dataset nào của ba ứng viên mỗi phần. Chỉ dùng: API metadata Kaggle/Hugging Face (HF), thống kê của HF datasets-server, HTTP range request, vài ảnh mẫu, và `train.csv` (file nhãn) của Cassava. Riêng chuỗi Delhi của ứng viên A1 đã được đọc đủ qua một lát khoảng 0.9 MB trên 44.9 MB, trong bộ nhớ, không lưu vào repo.

- **[V]** đã tự kiểm tra từ dữ liệu hoặc API.
- **[C]** theo mô tả của người đăng, chưa kiểm chứng.
- **[U]** chưa xác minh.

---

## Dataset đã chốt

### Part A — NASA POWER Daily, Delhi
| Mục | Giá trị |
|---|---|
| Nguồn chính | NASA POWER Daily Point API (chính thức), `api.v2.10.5` khi kiểm tra [V] |
| Tọa độ | latitude 28.6139, longitude 77.209; API trả geometry [77.209, 28.614], độ cao 206.37 m [V] |
| Khoảng thời gian | 2015-01-01 → 2025-12-31, daily, 4018 ngày |
| Time standard | `LST` (Local Solar Time) |
| Community | `RE` |
| Nguồn mô hình | `MERRA2`, `POWER` (theo header API) [V]; dữ liệu lưới/reanalysis, không phải trạm đo |
| Fill value | -999 (đổi thành NaN khi đọc) |
| Ngày kiểm tra API | 2026-12-04 |

| Biến | Đơn vị [V từ API] | Vai trò |
|---|---|---|
| `T2M` | °C | **Target** |
| `T2M_MAX` | °C | Biến phụ |
| `T2M_MIN` | °C | Biến phụ |
| `RH2M` | % | Biến phụ |
| `PS` | kPa | Biến phụ |
| `WS2M` | m/s | Biến phụ |
| `PRECTOTCORR` | mm/day | Biến phụ (nhiều số 0) |

**Đã kiểm tra:**
- API trả đủ 7 biến, không có -999 trong ba cửa sổ 10 ngày (2015-01-01, 2020-07-01, 2025-12-22) [V].
- Với `LST`, cả 7 biến khớp bản Hugging Face, sai lệch tuyệt đối lớn nhất 0.0 trên 30 ngày đó [V]. Với `UTC` thì lệch. Ghi chú "UTC-based solar day" trong data dictionary của bản HF vì vậy không khớp dữ liệu.
- Trên toàn bộ 4018 ngày của **bản HF**: không trùng ngày, không thiếu ngày, 7 biến không có ô trống, `T2M` ∈ [7.48, 41.23] [V]. Chuỗi đầy đủ từ API **chưa tải**, kiểm lại ở T04.

**`ALLSKY_SFC_SW_DWN`:** API cho thấy community `RE` trả kWh/m²/day và `AG` trả MJ/m²/day; giá trị bản HF trùng `RE` [V]. Vậy data dictionary của bản HF ghi sai đơn vị. Biến này vẫn **loại** vì không nằm trong bộ biến được duyệt.

**Lưu ý phân tích:** `T2M`, `T2M_MAX`, `T2M_MIN` liên quan chặt với nhau; kết quả Granger giữa chúng phải diễn giải thận trọng. Khi dự báo t+1 chỉ dùng giá trị đến ngày t.

**Tải lại (thực hiện ở T04):**

```text
https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,T2M_MAX,T2M_MIN,RH2M,PS,WS2M,PRECTOTCORR&community=RE&latitude=28.6139&longitude=77.209&start=20150101&end=20251231&format=JSON&time-standard=LST
```

1. Gọi URL bằng thư viện chuẩn, lưu nguyên JSON vào `data/raw/`.
2. Ghi version API, ngày truy cập, SHA-256.
3. Kiểm tra 4018 ngày, đơn vị, fill value.

NASA có thể xử lý lại dữ liệu giữa các version, nên checksum dùng để phát hiện thay đổi.

**Dự phòng** (khi API không dùng được): `EduDevCommons/global-city-climate-daily`, revision `af9051279f1a6f2bfc6843462fb8a7f51e383f4f`, file `city_climate_daily.csv`, lọc `city == "Delhi"`; license khai báo CC0-1.0.

**Ghi nguồn** (theo [Referencing Guide](https://power.larc.nasa.gov/docs/referencing/), đọc ngày 2026-12-04):
> The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division.
>
> The data was obtained from the POWER Project's Daily API, version 2.x.x, on YYYY/MM/DD.

Câu thứ hai được chỉnh cho dịch vụ Daily (mẫu trên trang viết "Hourly"); điền version và ngày truy cập thật khi tải. Trang này cũng đề nghị người dùng gửi thông báo về công bố/sản phẩm đến `larc-power-project@mail.nasa.gov` (tự nguyện; chưa gửi). Không tìm thấy mã license chuẩn trên trang đã đọc.

### Part B — PlantVillage, 10 lớp Tomato
| Mục | Giá trị |
|---|---|
| Repo | `geraldmc/plantvillage-full` |
| Revision | `f808f2706d3ce50ce14652d2b6863d3cc30cf9c4` |
| File | `data/train-00000-of-00002.parquet` (402,081,654 bytes), `data/train-00001-of-00002.parquet` (453,035,280 bytes) |
| Lọc | `host == "Tomato"`: 18,160 ảnh, 10 lớp |
| Ảnh | RGB gốc, 256×256, không augment [C: khớp `raw/color` của upstream] |
| Cột | `image`, `class_label`, `class_idx`, `host`, `disease`, `split`, `leaf_id`, `leaf_grouped` |
| Upstream tham chiếu | `mohanty/PlantVillage`, revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7` |

Mẫu URL tải: `https://huggingface.co/datasets/geraldmc/plantvillage-full/resolve/f808f2706d3ce50ce14652d2b6863d3cc30cf9c4/<file>` (hai file đã xác nhận mở được và có header `PAR1` [V]). Đọc bằng `pyarrow` (đã duyệt, chưa cài).

**Phạm vi thực nghiệm:** dùng toàn bộ ảnh Tomato hợp lệ (decode được, RGB, đúng kích thước; trùng lặp xử lý theo B1). Subsample chỉ được làm nếu giới hạn tính toán buộc phải thế **và** được phê duyệt riêng.

**Chống leakage:**
1. Với ảnh `leaf_grouped = true`: cùng `leaf_id` là cùng nhóm.
2. Chạy pHash trên toàn bộ ảnh; ảnh trùng/gần trùng được gộp vào cùng nhóm (gộp bắc cầu).
3. Split theo nhóm, sau đó mới augment train. Không dùng cột `split` có sẵn.

**Giới hạn khi thiếu leaf ID:** 6749/18,160 ảnh có `leaf_grouped = false` [V]; theo card, ID của chúng là ID giả theo từng ảnh [C]. pHash chỉ bắt được ảnh nhìn gần giống, **không đảm bảo** nhận ra hai góc chụp khác nhau của cùng một lá. Vẫn có thể còn leakage, nên điểm test có thể lạc quan.

**License và ghi nguồn:** mirror khai CC0-1.0, `mohanty/PlantVillage` khai CC BY-SA 3.0. Dự án áp dụng **CC BY-SA 3.0**: ghi nguồn, nêu rõ ảnh đã biến đổi, và ảnh dẫn xuất đưa lên book dùng cùng license. Không commit dữ liệu thô.
> Hughes, D. P. & Salathé, M. (2015). An open access repository of images on plant health. arXiv:1511.08060.
>
> Mohanty, S. P., Hughes, D. P. & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419.

---

## So sánh ứng viên Part A

| | A1: Global City Climate (NASA POWER), lọc Delhi | A2: Daily Delhi Climate | A3: Boston Weather 2013–2023 |
|---|---|---|---|
| Nguồn | [HF](https://huggingface.co/datasets/EduDevCommons/global-city-climate-daily) | [Kaggle](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data) | [Kaggle](https://www.kaggle.com/datasets/swaroopmeher/boston-weather-2013-2023) |
| Truy cập ẩn danh [V] | Được, không gated | Được | Được |
| License (khai báo trên trang) [V] | CC0-1.0 | CC0 | CC0 |
| Kích thước [V] | 44,859,635 bytes (CSV) | 78,199 + 7,100 bytes | 167,500 bytes |
| Số dòng | Delhi: **4018** [V]; toàn bộ 192,864 [C] | [U] | [U] ("hơn 3600" [C]) |
| Khoảng thời gian | 2015-01-01 → 2025-12-31 [V] | 2013-01-01 → 2017-04-24 [V đầu/cuối] | 2013-03-01 → 2023-03-01 [V đầu/cuối] |
| Daily liên tục | Có: 4018 ngày duy nhất = 4018 ngày lịch [V] | [U]; hai file cùng có ngày 2017-01-01 với giá trị khác nhau [V] | [U] |
| Biến số | 20 biến khí tượng + biến dẫn xuất [V] | 4: meantemp, humidity, wind_speed, meanpressure [V] | 7: tavg, tmin, tmax, prcp, wdir, wspd, pres [V] |
| Missing | 20 biến khí tượng: 0 ô trống ở Delhi [V]; `aridity_index`: 2286 trống [V] | [U] | Có (wdir, tavg, pres ngay trong mẫu đầu) [V]; tỷ lệ [U] |
| Target dương | T2M ∈ [7.48, 41.23] °C [V] | Mẫu dương; min toàn chuỗi [U] | Không: có nhiệt độ âm [V] |
| Rủi ro | Reanalysis/model grid, không phải trạm đo [C]; bản đăng mới của bên thứ ba | `meanpressure` = 59.0 hPa tại 2017-01-01 trong file test [V]; chuỗi ngắn | Missing thật làm rối thí nghiệm A2; cần dịch gốc cho log/Box-Cox/multiplicative |

**Lý do chọn A1:** 11 năm daily liên tục, không thiếu ở các biến cần dùng (mask MCAR 5% có ground truth đầy đủ); `T2M` dương nên log, Box-Cox, multiplicative áp dụng trực tiếp; nhiều biến cho Granger. `T2MWET` có min đúng 0.0 và max đúng 30.0, trông bất thường, không dùng. HF viewer của repo này bị lỗi (trộn CSV dữ liệu với data dictionary).

---

## So sánh ứng viên Part B

| | B1: PlantVillage, subset Tomato | B2: Cassava Leaf Disease | B3: Paddy Doctor |
|---|---|---|---|
| Nguồn | [HF geraldmc/plantvillage-full](https://huggingface.co/datasets/geraldmc/plantvillage-full) | [HF mirror](https://huggingface.co/datasets/Engineer101/cassava-leaf-disease-classification) | [HF Project-AgML](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) |
| Truy cập ẩn danh [V] | Được, không gated | Được, không gated | Được, không gated |
| License | Mirror: CC0 [V khai báo]; [repo mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage): **CC BY-SA 3.0** [V khai báo] | Mirror khai MIT; điều khoản cuộc thi gốc [U] | Không khai báo [V] |
| Số ảnh [V] | **18,160** tomato / 54,304 tổng | 21,397 | 10,407 |
| Số lớp [V] | **10** | 5 | 10 |
| Max/min lớp [V] | 5357 / 373 ≈ 14.4 | 13158 / 1087 ≈ 12.1 | 1764 / 337 ≈ 5.2 |
| Kích thước ảnh | 256×256 RGB [V thống kê + mẫu] | 800×600 RGB [V 1 ảnh; thống kê server báo một chiều = 800] | 480×640 [V mẫu] |
| Dung lượng tải [V] | 855 MB (parquet, cả 38 lớp) | 2.56 GB | 820 MB |
| Ảnh augment | Ảnh gốc khớp `raw/color` [C] | [U] | [U] |
| Rủi ro trùng | Nhiều ảnh cùng một lá; có `leaf_id` [V] | Không có thông tin nhóm [V schema file nhãn/mirror: U] | Không có thông tin nhóm [V schema] |

Phân bố lớp:
- **B1 (tomato):** Yellow_Leaf_Curl_Virus 5357, Bacterial_spot 2127, Late_blight 1909, Septoria_leaf_spot 1771, Spider_mites 1676, healthy 1591, Target_Spot 1404, Early_blight 1000, Leaf_Mold 952, mosaic_virus 373.
- **B2:** CBB 1087, CBSD 2189, CGM 2386, CMD 13158, Healthy 2577.
- **B3:** blast 1738, normal 1764, hispa 1594, dead_heart 1442, tungro 1088, brown_spot 965, downy_mildew 620, bacterial_leaf_blight 479, bacterial_leaf_streak 380, bacterial_panicle_blight 337.

Ứng viên đã loại sớm: [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease) (license "Unknown" [V]); các bộ gộp/augment sẵn.

### Lý do chọn B1, 10 lớp Tomato
- 256×256 > 128: resize 32/64/128 đều là thu nhỏ, SSIM/PSNR có ý nghĩa.
- 10 lớp cùng một loại cây: bài toán là phân loại bệnh, không bị loài cây làm dễ.
- Imbalance ≈ 14.4 > 3 cho nội dung thảo luận B1.
- Có `leaf_id` để hạn chế leakage.

| Yêu cầu | Phù hợp với B1 |
|---|---|
| B1 EDA, pHash | Đủ lớp/ảnh; pHash chưa chạy, tỷ lệ trùng [U] |
| B2 ablation (Logistic Regression) | Được |
| B3 resize, SSIM, PSNR | Được (so với 256×256) |
| B4 color spaces, PCA k=50 | Được (RGB) |
| B5 normalization, KS | Được |
| B6 augmentation, t-SNE | Được; t-SNE nên chạy trên mẫu |
| B7 PCA toàn bộ | Được; cần theo dõi RAM (có thể dùng IncrementalPCA) |
| B8 edges, ANOVA | Được; nền ảnh/bóng có thể tạo cạnh giả |

**Hạn chế phải nêu:**
- Ảnh chụp trong điều kiện phòng lab, nền đơn giản: model có thể học nền; không suy ra hiệu năng ngoài đồng ruộng.
- Trong 18,160 ảnh tomato có **6749 ảnh `leaf_grouped = false`** [V], tức không có nhóm lá thật. `leaf_id` không đủ chống leakage; phải kết hợp pHash và group split.

**Chi phí tính toán (ước tính, chưa đo):** 18,160 ảnh × 128×128×3 ở float32 ≈ 3.6 GB chỉ cho ma trận đặc trưng. Mặc định dùng toàn bộ; phương án khác cần phê duyệt riêng.

---

## Kiểm tra dữ liệu đầy đủ (chuyển sang task cài đặt)
1. T04: tải A (API) và B (parquet), ghi checksum; kiểm số ngày, schema, đơn vị, số ảnh theo lớp, ảnh lỗi. Cài và pin `pyarrow`.
2. T20: pHash, tỷ lệ trùng.
3. T21: group split và kiểm tra không có nhóm nằm ở hai tập.
