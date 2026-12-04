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
| D15 | Thêm `pyarrow` để đọc parquet; tải file bằng thư viện chuẩn | Một dependency, không cần `datasets`/`huggingface_hub` | Áp dụng: `pyarrow==26.0.1` |
| D16 | Tải trọn dataset ở T04 | Phạm vi được duyệt | Đã thực hiện ở T04 |
| D17 | Deploy bằng GitHub Actions (`.github/workflows/deploy.yml`): `ubuntu-24.04`, Python 3.11, `checkout@v7`, `setup-python@v7`, `configure-pages@v6`, `upload-pages-artifact@v5`, `deploy-pages@v5` | Action chính thức; tag major đã kiểm tra tồn tại; không cần token riêng | Đã chạy thành công trên GitHub (commit `f7715d4`) |
| D18 | `execute_notebooks: force` và build với `-W --keep-going` | Đã thử: không có `-W` thì notebook lỗi vẫn exit 0; `auto` bỏ qua notebook đã có output | Áp dụng. Xem lại thời gian chạy CI khi có notebook nặng (T10+, T20+) |
| D19 | Trích ảnh Tomato ra file JPEG riêng, giữ nguyên bytes gốc; mô tả bằng `manifest_<mode>.csv` | Task sau đọc từng ảnh, không nạp hết vào RAM; tốn thêm khoảng 288 MB đĩa | Áp dụng |
| D20 | Không tự động chuyển sang bản Hugging Face khi NASA API lỗi; báo lỗi rõ ràng | Đổi nguồn âm thầm làm giảm tái sản xuất; API đã chạy được. Chuyển sang dự phòng cần sửa code có chủ đích | Áp dụng |
| D21 | QUICK = 20 ảnh/lớp (seed 42), chuỗi thời gian giữ đầy đủ; FULL = toàn bộ | QUICK chỉ để smoke test | Áp dụng |
| D22 | Kiểm tra ảnh yêu cầu đủ cả 10 lớp đã duyệt (thay cho ngưỡng ≥ 5 lớp) | Thiếu một lớp là sai phạm vi đã duyệt | Áp dụng |
| D23 | Notebook tự tải dữ liệu qua `data_loader`; CI tải NASA POWER ở mỗi lần build | Đề yêu cầu mã chuẩn bị dữ liệu chạy từ notebook. Build phụ thuộc API; nếu API lỗi thì build fail rõ ràng (D20) | Áp dụng cho Part A; Part B cần quyết định riêng (855 MB) |
| D24 | EDA dùng toàn chuỗi chỉ để mô tả; số lag `p` cho dự báo chọn lại trên train ở T16 | Tránh leakage | Áp dụng |
| D25 | A2: polynomial bậc 2/3 = đa thức cục bộ qua k+1 quan sát gần nhất (luôn có điểm hai phía; cách đều thì lấy điểm sớm hơn); cubic spline = một spline *not-a-knot* toàn chuỗi | `pandas.interpolate(polynomial, order=3)` trùng cubic spline (lệch tối đa 1.4e-14) nên không phải cấu hình riêng | Áp dụng |
| D26 | A2: che `round(0.05·n)` điểm, không che ngày đầu/cuối; seed 42; 30 seed (0-29) chỉ để sensitivity | Mọi phương pháp chấm trên cùng một tập điểm | Áp dụng |
| D27 | A2: Ljung-Box trên sai số tại điểm che theo thứ tự thời gian, h = 10 (thêm 5, 20); không điền 0 vào ngày khác | Điểm che cách nhau không đều; đây không phải kiểm định tự tương quan hằng ngày | Áp dụng |
| D28 | Linear chỉ dùng cho tái tạo ngoại tuyến; pipeline dự báo chỉ được dùng cách điền causal (xác nhận D07) | Nội suy hai phía dùng giá trị tương lai | Áp dụng |
| D29 | A3: đặc tả chính `c`, `ct` báo cáo riêng; alpha 0.05; ADF chọn lag bằng AIC, KPSS và PP dùng bandwidth tự động; p-value KPSS ngoài bảng ghi dạng bất đẳng thức | A1 không thấy trend đơn điệu; không báo cáo giá trị chặn như giá trị chính xác | Đã áp dụng (T12) |
| D30 | Khi cần chuỗi gần dừng cho phân tích thống kê dùng diff 1; không dùng log/Box-Cox; không bắt buộc biến đổi target cho Random Forest | Test không phân biệt được các biến đổi; chọn theo mùa vụ còn lại, variance, ACF, số quan sát | Đề xuất; diff 1 cho Granger xét từng biến ở T17; xem lại ở T16 |
| D31 | A4: chu kỳ 365, giữ ngày 29/2; classical không extrapolate trend; STL `seasonal=13`, `trend=619`, `low_pass=367`, `robust=True` | Chọn theo quy tắc, không dò để residual nhỏ nhất; độ nhạy báo cáo trong notebook | Đã áp dụng (T13) |
| D32 | So sánh phân rã bằng sai số tái dựng theo °C trên cùng timestamp (multiplicative: y - T*S) | Residual multiplicative là tỷ số, không so trực tiếp với °C | Đã áp dụng (T13) |
| D33 | STL là phân rã chính để mô tả và làm nền cho A6; additive làm baseline; không khuyến nghị multiplicative | STL có residual ở mọi ngày, mùa vụ đổi chậm, robust; variance ratio gần như ngang nhau; gốc 0 của °C là quy ước | Đề xuất, dùng ở T15; không dùng làm feature dự báo (D08) |
| D34 | A5: dự báo t+1 từ cuối ngày t; rolling trailing gồm ngày t; đặc trưng lịch mô tả ngày t; target giữ riêng | Căn thời gian nhất quán, không dùng dữ liệu tương lai | Đã áp dụng (T14); lịch của ngày t+1 có thể thử ở T16 |
| D35 | A5: cửa sổ 7, 30, 90; 5 thống kê; không điền warm-up; skew không xác định giữ NaN | Ba thang thời gian (tuần, tháng, mùa) | Đã áp dụng (T14) |
| D36 | Ngày lễ: `holidays` `IN`/`DL`, loại `public`, ngôn ngữ cố định `en_IN` | Thư viện hỗ trợ `DL` nhưng kết quả trùng lịch quốc gia; không có bằng chứng lễ ảnh hưởng nhiệt độ | Đã áp dụng (T14) |
| D37 | A6: ngưỡng chính \|z\| > 3, modified z > 3.5, contamination 0.01; độ nhạy 2.5/3/3.5, 3/3.5/4, 0.005/0.01/0.02 | Quy ước phổ biến; không có nhãn để tối ưu, không chỉnh để các phương pháp khớp nhau | Đã áp dụng (T15) |
| D38 | Isolation Forest: cửa sổ trailing 7 ngày `T2M` gốc, gán ngày kết thúc, 100 cây, seed 42 | Đơn giản, đúng đề; hạn chế: không biết ngữ cảnh mùa vụ, nhạy với seed | Đã áp dụng (T15) |
| D39 | Đề xuất STL residual + MAD cho sàng lọc hồi cứu; giữ nguyên mọi quan sát; cờ không làm feature dự báo | Chọn theo thiết kế (bỏ trend, mùa vụ; robust), không phải theo độ chính xác; fit toàn chuỗi gây leakage | Áp dụng |
| D40 | A7: chia 70/15/phần còn lại theo target date (floor trên 4017 target); fit chỉ trên train, không fit lại trên train+validation; test chỉ dùng sau khi chốt | Đơn giản, không dùng test để chọn | Đã áp dụng (T16) |
| D41 | p chọn trong ứng viên = độ dài chuỗi lag liên tiếp từ lag 1 có \|PACF\| đạt 0.5, 0.1, 1.96/sqrt(n); chọn bằng val RMSE (p = 6) | Vừa ý nghĩa thống kê vừa độ lớn; không lấy lag xa lẻ loi | Đã áp dụng (T16) |
| D42 | Đặc trưng phân rã cho dự báo (M5): 3 harmonic fit trên train, trend trailing 30 ngày, residual; không dùng STL toàn chuỗi (chốt D08) | Đề bài A7 yêu cầu chuỗi đã phân rã; STL ở A4 dùng dữ liệu tương lai | Đã áp dụng (T16); M5 là bổ sung ngoài M0-M4 |
| D43 | Ablation dùng chung `max_features=1/3`; tinh chỉnh 8 cấu hình trên nhóm tốt nhất; chốt M2 với `max_features=1.0` theo val RMSE | Giao thức định trước; kết quả test kém persistence được giữ nguyên | Đã áp dụng (T16) |
| D44 | A8: mỗi biến lấy dạng đầu tiên (level, khử mùa vụ, khử mùa vụ + diff 1) đạt ADF/PP bác bỏ, KPSS không bác bỏ, month R² < 5%; mưa dùng log1p | Ba test không phát hiện mùa vụ cố định (A3); quy tắc chốt trước khi chạy Granger | Đã áp dụng (T17) |
| D45 | A8: lag chính = BIC của VAR 7 biến (4), tối đa 14; lag khác chỉ là độ nhạy | Không chọn lag theo số kết quả có ý nghĩa | Đã áp dụng (T17) |
| D46 | A8: BH-FDR trên 42 test (Holm để đối chiếu); đồ thị theo p đã hiệu chỉnh; ma trận hàng = source | Kiểm soát false positive khi test nhiều | Đã áp dụng (T17) |
| D47 | A8: conditional VAR loại `T2M_MAX`, `T2M_MIN`; vẽ đồ thị bằng matplotlib, không thêm `networkx` vào requirements | Chồng lấn với `T2M`; không cần dependency mới | Đã áp dụng (T17) |
| D48 | B1: cường độ = BT.601 luma, std population; histogram 256 bin trên mọi pixel; KDE trên 10 pixel mỗi ảnh (seed 42), bandwidth Scott | KDE trên toàn bộ pixel quá đắt; mẫu phủ mọi ảnh | Đã áp dụng (T20) |
| D49 | pHash `hash_size=8`, ngưỡng ứng viên d≤5 (thực chất ≤4 vì khoảng cách luôn chẵn); khảo sát 2/5/8; tìm chính xác mọi cặp (chốt ngưỡng của D13) | d≤2 sót cặp trông cùng lá; d≥6 nhiều false positive, d=8 nối chuỗi | Đã áp dụng (T20) |
| D50 | Chỉ loại ảnh trùng pixel: cùng lớp giữ 1 (ưu tiên `leaf_id` tin cậy, rồi `image_id` nhỏ nhất); khác lớp loại hết. Gần trùng chỉ gộp nhóm, kể cả khác lớp. Không xóa file | Gộp thừa không gây leakage; không tự sửa nhãn | Đã áp dụng (T20) |
| D51 | Không dùng số `Leaf <n>` trong tên file để gộp nhóm | Ý nghĩa chưa kiểm chứng | Còn mở, quyết định ở T21 |
| D52 | Part B trên CI: notebook tự tải qua `data_loader` (giải quyết phần còn mở của D23); không đổi workflow, không dùng QUICK | Tái sản xuất từ đầu; rủi ro tải 855 MB từ Hugging Face | Đã áp dụng (T20); chưa kiểm chứng trên CI |
