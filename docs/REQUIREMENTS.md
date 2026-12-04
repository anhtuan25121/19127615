# Data Preprocessing - Yêu cầu đồ án

> Nguồn: nội dung đề bài chính thức do sinh viên cung cấp từ https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/ . Tài liệu này hệ thống hóa toàn bộ yêu cầu áp dụng cho hai hướng đã chọn; không phải bản sao nguyên văn toàn bộ đề bài. Các hướng Tabular và Text không được chọn nên được lược bỏ.

## 1. Phạm vi
- Đồ án cá nhân CSC14004 - Nguyễn Anh Tuấn, MSSV 19127615.
- Phần (a): chọn đúng một trong Tabular và Time Series. Đã chọn Time Series (30%).
- Phần (b): chọn đúng một trong Image và Text. Đã chọn Image (30%).
- Chất lượng mã nguồn và cuốn book: 40%.
- [Nâng cao] là yêu cầu mang lại điểm thưởng theo mô tả đề bài; tổng điểm tối đa 100%. Một số nội dung nâng cao xuất hiện trong rubric, nên cần chú ý khi triển khai.

## 2. Phần A - Time Series (30%)
### A1. Dataset và EDA trước tiền xử lý
- Dataset trải dài ít nhất 2 năm, tần suất ngày hoặc giờ. Gợi ý: chứng khoán, thời tiết/khí hậu, năng lượng, COVID-19.
- Vẽ time plot, nhận xét trend, seasonality và noise.
- Vẽ ACF và PACF, xác định lag tối đa cụ thể, ví dụ min(10 log10(n), n/5), với n là số khoảng thời gian; nhận xét cấu trúc tương quan.
- Tính rolling mean và standard deviation với cửa sổ 7, 30, 90 ngày hoặc tương đương; có thể trực quan hóa và nhận xét tính dừng sơ bộ.

### A2. Xử lý khoảng trống và nội suy
- Tạo nhân tạo 5% khoảng trống theo MCAR.
- So sánh forward fill, linear interpolation, polynomial interpolation bậc 2 và 3, cubic spline interpolation.
- Tính MAE, RMSE điền khuyết cho mỗi phương pháp; kiểm định Ljung-Box trên phần dư để kiểm tra tự tương quan.

### A3. Kiểm định tính dừng
- Áp dụng ADF, KPSS, Phillips-Perron (PP) cho chuỗi gốc; báo cáo p-value và kết luận.
- Nếu không dừng, áp dụng differencing bậc 1 và 2, logarithm, Box-Cox. Kiểm định lại sau mỗi biến đổi cho đến khi đạt tính dừng.

### A4. Phân rã chuỗi
- Additive và Multiplicative decomposition bằng statsmodels.
- STL decomposition (Seasonal-Trend decomposition using LOESS), chọn chu kỳ mùa vụ phù hợp.
- Đánh giá bằng residual variance ratio; lấy chuỗi deseasonalized và detrended làm nền cho bước tiếp theo.

### A5. Trích xuất đặc trưng
- Mã hóa chu kỳ ngày trong tuần và tháng trong năm bằng sin(2πt/T), cos(2πt/T).
- Thêm ngày lễ và sự kiện đặc biệt dùng holidays.
- Rolling mean, std, min, max, skewness với nhiều kích thước cửa sổ.

### A6. Phát hiện dị thường
- So sánh Z-score trên chuỗi đã deseasonalize, Isolation Forest trên cửa sổ trượt, và Autoencoder 1D hoặc STL residual thresholding.
- Đánh dấu dị thường trên time plot và thảo luận nguyên nhân có thể.

### A7. Ma trận đặc trưng và dự báo
- Lag features t−1, t−2, …, t−p; xác định p từ PACF.
- Thêm rolling statistics nhiều cửa sổ, đặc trưng thời gian và chuỗi đã phân rã.
- Huấn luyện Random Forest Regressor dự báo t+1; báo cáo MAE, RMSE trên test set làm bằng chứng định lượng cho chất lượng tiền xử lý.

### A8. [Nâng cao] Granger Causality
- Với dữ liệu đa biến, kiểm định liệu X có Granger-cause Y hay không.
- Lập ma trận nhân quả và trực quan hóa đồ thị có hướng.

## 3. Phần B - Image Data (30%)
### B1. Dataset và EDA trước tiền xử lý
- Dataset ít nhất 5 lớp và 5000 ảnh. Gợi ý: Chest X-Ray, NIH Chest X-rays, New Plant Diseases Dataset.
- Tính và trực quan hóa phân phối pixel toàn tập bằng histogram và KDE theo từng kênh màu.
- Tính tỷ lệ mỗi lớp; kiểm tra lớp lớn nhất có vượt gấp 3 lần lớp nhỏ nhất không.
- Phát hiện ảnh trùng hoặc gần trùng bằng perceptual hash (pHash); báo cáo tỷ lệ và xử lý.
- Tính mean intensity và standard deviation theo lớp; thể hiện bằng boxplot phân lớp.

### B2. Yêu cầu đánh giá xuyên suốt
- Cài đặt đầy đủ và đo lường định lượng tác động của mỗi kỹ thuật.
- Ablation study: so sánh kết quả phân loại đơn giản (k-NN hoặc Logistic Regression) trước và sau khi áp dụng mỗi kỹ thuật.

### B3. Resize và chất lượng ảnh
- Ít nhất 3 kích thước, ví dụ 32×32, 64×64, 128×128.
- Tính SSIM và PSNR so với ảnh gốc cho từng kích thước.
- Vẽ đường cong SSIM theo kích thước và biện luận lựa chọn.

### B4. Không gian màu
- So sánh ít nhất 3 trong RGB, Grayscale, HSV, LAB.
- Với từng không gian, tính explained variance của PCA với k=50 thành phần.
- Thảo luận không gian nào bảo toàn thông tin tốt nhất cho phân loại.

### B5. Normalization
- So sánh Min-Max [0,1], Min-Max [−1,1], Z-score toàn tập, Z-score từng kênh.
- Dùng KS test đánh giá khác biệt phân phối trước/sau chuẩn hóa; báo cáo p-value và diễn giải.

### B6. Augmentation
- Pipeline ít nhất 5 phép biến đổi, ví dụ lật ngang/dọc, xoay, cắt ngẫu nhiên, nhiễu Gaussian, điều chỉnh độ sáng, tương phản.
- So sánh t-SNE của tập gốc và tập augment để đánh giá tác động lên phân phối đặc trưng.

### B7. [Nâng cao] PCA trên đặc trưng ảnh
- Chiếu toàn bộ dataset lên không gian PCA; vẽ scree plot.
- Xác định số thành phần giải thích 90%, 95%, 99% phương sai.
- Trực quan hóa 2D hoặc 3D bằng PCA và t-SNE, tô màu theo nhãn; thảo luận mức độ tách lớp.

### B8. [Nâng cao] Edge detection
- Sobel, Prewitt, Canny; ít nhất 2 bộ siêu tham số mỗi loại.
- Tính Edge Density = tỷ lệ pixel cạnh trên tổng pixel theo lớp.
- Kiểm định ANOVA một chiều giữa các lớp; kết luận khả năng phân biệt lớp của thông tin cạnh.

## 4. Yêu cầu kỹ thuật
- Toàn bộ cài đặt bằng Python. Notebook là nguồn trực tiếp của book, mỗi chương phân tích/báo cáo tương ứng notebook có ô code và Markdown.
- Thư viện được liệt kê: numpy, pandas, matplotlib, seaborn, scikit-learn, scipy, statsmodels, opencv-python hoặc Pillow, nltk hoặc spacy, missingno, imbalanced-learn, thư viện tải dữ liệu Hugging Face/Kaggle; Deep Learning: TensorFlow, PyTorch.
- Các thư viện bổ sung cần cho kỹ thuật cụ thể (ví dụ PP, holidays, SSIM) cần được xác nhận phù hợp quy định; không tự coi danh sách thư viện là đã được mở rộng.
- Tất cả score, p-value và kết quả số phải lưu trong biến Python và in ra.
- Mỗi kỹ thuật có Markdown giải thích lý thuyết và công thức nếu có, code cài đặt, Markdown phân tích kết quả.
- Báo cáo trong book: phân tích so sánh, thảo luận kết quả và giải thích chi tiết.

## 5. Tổ chức và nộp bài
- Một repository GitHub cá nhân duy nhất chứa mã nguồn và nguồn xây dựng book; lịch sử commit truy xuất được.
- Một Jupyter Book duy nhất công khai qua GitHub Pages; có thể chọn công cụ dựng book tĩnh, miễn có đầy đủ nguồn và hướng dẫn build.
- README có họ tên, MSSV, mô tả dataset, hướng dẫn cài đặt môi trường/build book và link tài nguyên ngoài.
- requirements.txt ghi phiên bản cụ thể của toàn bộ thư viện.
- Dữ liệu lớn host công khai trên Hugging Face hoặc Kaggle, link trong README, không push dữ liệu thô lớn. Ưu tiên dataset công khai có sẵn trên hai nền tảng.
- Mã tải và chuẩn bị dữ liệu nằm trong notebook hoặc được notebook import từ file phụ trợ.
- Cấu trúc repository dễ hiểu; mẫu đề bài gồm README.md, requirements.txt, book/index.md, notebook phân tích/tiền xử lý hai loại dữ liệu đã chọn, report.md, data/raw, data/processed. Có thể dùng cấu trúc khác rõ ràng.
- Book phải build thành công và chạy sạch từ đầu tới cuối. Chương lỗi runtime không được chấm.
- Nộp duy nhất link GitHub Pages của book trên Moodle, duy trì link ổn định đến hết kỳ chấm.
- Đồ án nằm trong phạm vi vấn đáp cuối kỳ.

## 6. Rubric áp dụng
| Tiêu chí | Điểm |
|---|---:|
| A: Kiểm định tính dừng và phân rã STL | 10% |
| A: Phát hiện dị thường và xây dựng ma trận đặc trưng | 10% |
| A: Dự báo RF Regressor và Granger causality | 10% |
| B: Thống kê dataset với pHash, class imbalance và KS | 10% |
| B: Kỹ thuật tiền xử lý đúng, SSIM và PSNR | 10% |
| B: Ablation study, PCA và t-SNE | 10% |
| Mã sạch, chú thích, tái sản xuất được | 10% |
| Repository cá nhân, cấu trúc book và README đầy đủ | 10% |
| Các chương báo cáo: phân tích so sánh, thảo luận | 20% |
| Tổng | 100% |

- Xuất sắc (90-100% điểm phần): kết quả đúng, phân tích sâu, diễn giải thống kê chặt chẽ, nhận xét phê bình.
- Tốt (70-89%): kết quả đúng hoặc hợp lý, có phân tích nhưng thiếu chiều sâu hoặc kiểm định.
- Đạt (50-69%): cài đặt đúng nhưng thiếu phân tích hoặc so sánh, lập luận chưa thuyết phục.
- Chưa đạt (<50%): kỹ thuật không phù hợp, thiếu nhiều yêu cầu, book không build được hoặc trình bày khó hiểu.

## 7. Quyết định triển khai của sinh viên (không phải yêu cầu cứng của giảng viên)
- A: dữ liệu thời tiết đa biến theo ngày; B: ảnh bệnh lá cây. Nguồn và số mẫu chưa xác minh, phải kiểm tra trước khi chốt.
- Ưu tiên Python 3.11, code đơn giản, notebook tiếng Việt có thuật ngữ tiếng Anh, CPU-compatible, seed cố định.
- Chọn STL residual thresholding thay Autoencoder; Logistic Regression cho ablation; so sánh cả bốn không gian màu.
- Dự kiến thực hiện cả Granger, PCA nâng cao và edge detection.
- Tránh leakage: chia chuỗi theo thời gian, chỉ dùng đặc trưng khả dụng tại thời điểm dự báo; fit preprocessing trên train khi đánh giá mô hình; xử lý trùng ảnh trước chia tập; augmentation chỉ trên train.
- Không giả lập số liệu, không coi smoke test là thực nghiệm cuối. Mọi kết quả cần được thực thi và kiểm chứng.
