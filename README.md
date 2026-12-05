# Data Preprocessing - Time Series và Image

- Môn học: CSC14004 - Data Mining and Applications
- Sinh viên: Nguyễn Anh Tuấn
- MSSV: 19127615

## Nội dung
- Part A: Time Series Preprocessing
- Part B: Image Data Preprocessing

Đã có phần tải và kiểm tra dữ liệu, chương [A1 - EDA](book/timeseries/a1_eda.ipynb), [A2 - Imputation](book/timeseries/a2_imputation.ipynb), [A3 - Stationarity](book/timeseries/a3_stationarity.ipynb), [A4 - Decomposition](book/timeseries/a4_decomposition.ipynb), [A5 - Features](book/timeseries/a5_features.ipynb), [A6 - Anomaly](book/timeseries/a6_anomaly.ipynb), [A7 - Forecasting](book/timeseries/a7_forecasting.ipynb) và [A8 - Granger](book/timeseries/a8_granger.ipynb); phần ảnh có [B1 - EDA ảnh](book/image/b1_eda.ipynb) và [B2 - Split và baseline](book/image/b2_baseline.ipynb), [B3 - Resize, SSIM, PSNR](book/image/b3_resize.ipynb), [B4 - Không gian màu](book/image/b4_color_spaces.ipynb), [B5 - Chuẩn hóa, KS test](book/image/b5_normalization.ipynb), [B6 - Augmentation, t-SNE](book/image/b6_augmentation.ipynb), [B7 - PCA, t-SNE](book/image/b7_pca.ipynb), [B8 - Edge detection, ANOVA](book/image/b8_edges.ipynb). Các chương kỹ thuật A1-A8 và B1-B8 đã có; chương tổng hợp và nộp bài (từ T30) chưa làm.

## Dataset
Chi tiết, hướng dẫn tải lại và hạn chế: [docs/DATASETS.md](docs/DATASETS.md). Dữ liệu được tải bằng lệnh ở mục "Chuẩn bị dữ liệu".

| Phần | Dataset | Mô tả | License / điều kiện | Link |
|---|---|---|---|---|
| A | NASA POWER Daily, Delhi (28.6139, 77.209) | 2015-01-01 → 2025-12-31, `LST`; target `T2M`; thêm `T2M_MAX`, `T2M_MIN`, `RH2M`, `PS`, `WS2M`, `PRECTOTCORR`; reanalysis, không phải trạm đo | Ghi nguồn theo NASA POWER | [API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/), dự phòng: [Hugging Face](https://huggingface.co/datasets/EduDevCommons/global-city-climate-daily) |
| B | PlantVillage, 10 lớp Tomato (`geraldmc/plantvillage-full` @ `f808f27`) | 18,160 ảnh RGB 256×256 | CC BY-SA 3.0 (mirror khai CC0-1.0) | [Hugging Face](https://huggingface.co/datasets/geraldmc/plantvillage-full), [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) |

**Ghi nguồn Part A:** The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division. The data was obtained from the POWER Project's Daily API, version 2.10.5, on 2026/12/04.

**Ghi nguồn Part B (CC BY-SA 3.0):** Hughes & Salathé (2015), arXiv:1511.08060; Mohanty, Hughes & Salathé (2016), *Frontiers in Plant Science*, 7, 1419. Ảnh dẫn xuất trong book là ảnh đã biến đổi, dùng cùng license.

Dữ liệu thô không được đưa vào Git.

## Cài đặt
Cần Python 3.11. Trên Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Chuẩn bị dữ liệu
Một lệnh, chạy từ thư mục gốc sau khi đã cài `requirements.txt`:

```powershell
.venv\Scripts\python.exe -m src.data_loader
```

- Tải khoảng 855.6 MB (NASA POWER 0.47 MB, PlantVillage 855.1 MB); cần khoảng 1.15 GB đĩa. Không cần tài khoản hay token.
- Chạy lại sẽ dùng cache: kiểm tra SHA-256 của file parquet, không tải lại. File hỏng được đổi tên thành `*.corrupt` rồi tải lại.
- `--mode quick`: 20 ảnh mỗi lớp, **chỉ để phát triển và smoke test**, không dùng làm kết quả. Chế độ này vẫn cần hai file parquet. Chuỗi thời gian luôn đầy đủ.
- `--only timeseries` hoặc `--only images`: chạy một phần.

| Đầu ra (không commit) | Nội dung |
|---|---|
| `data/raw/` | JSON gốc của NASA POWER (kèm `.meta.json`), hai file parquet |
| `data/processed/tomato_full/` | 18,160 ảnh JPEG, giữ nguyên bytes gốc |
| `data/processed/manifest_full.csv` | đường dẫn, lớp, kích thước, tính hợp lệ, `leaf_id`, `leaf_grouped`, SHA-256 |
| `data/processed/report_*.json` | số liệu kiểm tra |

Phân tích ảnh B1 (histogram, SHA-256, pHash, bảng giữ/loại và nhóm ảnh), ghi vào `data/processed/image/eda_full/`:

```powershell
.venv\Scripts\python.exe -m src.image.eda              # dùng cache nếu khớp
.venv\Scripts\python.exe -m src.image.eda --recompute  # tính lại từ ảnh
```

Split cố định cho phần ảnh (dùng chung cho mọi thí nghiệm sau), ghi vào `data/processed/image/split/` và kiểm tra checksum:

```powershell
.venv\Scripts\python.exe -m src.image.split
```

Chương B3 đo SSIM, PSNR trên toàn bộ ảnh và fit ba độ phân giải: mất khoảng 16 phút trên máy 12 luồng, cần khoảng 4 GB RAM trống (đỉnh 3.6 GB ở 128×128). Khi chạy lâu, tắt chế độ ngủ của máy: thời gian ngủ bị tính vào giới hạn 600 s mỗi ô.

Chương B4 so sánh RGB, Grayscale, HSV, LAB (PCA 50 thành phần và Logistic Regression): mất khoảng 5 phút trên cùng máy, đỉnh bộ nhớ mỗi tiến trình khoảng 0.7 GB.

Chương B5 so sánh bốn cách chuẩn hóa (kiểm định KS và Logistic Regression): mất khoảng 4 phút trên cùng máy, đỉnh bộ nhớ mỗi tiến trình fit khoảng 0.5 GB.

Chương B6 tạo một ảnh augment cho mỗi ảnh train (trong bộ nhớ, không ghi ra đĩa), chạy t-SNE và ba cấu hình Logistic Regression: mất khoảng 7 phút trên cùng máy, đỉnh bộ nhớ khoảng 1 GB cho notebook và 0.6 GB cho mỗi tiến trình fit.

Chương B7 fit PCA đầy đủ (3072 thành phần) trên toàn bộ ảnh train, chạy t-SNE và năm cấu hình Logistic Regression: mất khoảng 4-5 phút trên cùng máy, đỉnh bộ nhớ khoảng 1.2 GB cho notebook và 0.6 GB cho mỗi tiến trình fit.

Chương B8 trích cạnh (Sobel, Prewitt, Canny) trên toàn bộ ảnh bằng tối đa 8 tiến trình, chạy ANOVA và tám cấu hình Logistic Regression: mất khoảng 6 phút trên cùng máy, đỉnh bộ nhớ khoảng 0.6-0.7 GB cho notebook và 0.65 GB cho tiến trình fit lớn nhất.

Notebook B2 tải thêm 3 file leaf map (khoảng 127 KB) từ GitHub `spMohanty/PlantVillage-Dataset` ở commit cố định, chỉ để kiểm chứng tên file.

Notebook B1 tự tải dữ liệu nếu máy chưa có, kể cả trên CI (khoảng 855 MB).

Gọi từ notebook trong `book/`:

```python
import sys
from pathlib import Path
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "config.py").is_file())
sys.path.insert(0, str(root))

from src.data_loader import load_timeseries, prepare_images, iter_images
ts, ts_report = load_timeseries()
manifest, img_report = prepare_images("full")
```

## Kiểm thử
```powershell
.venv\Scripts\python.exe -m pytest
```

## Build book

Build sạch, giống lệnh trên CI (chạy sau khi đã kích hoạt `.venv`):

```powershell
$env:PYTHONUTF8 = "1"
jupyter-book clean book --all
jupyter-book build book -W --keep-going
```

Kết quả nằm ở `book/_build/html/index.html`. `-W` làm lệnh trả lỗi khi có cảnh báo, kể cả notebook chạy lỗi; không có `-W` thì lệnh vẫn báo thành công.

## GitHub Pages

Trang đã publish: https://anhtuan25121.github.io/19127615/ (kiểm tra ngày 2026-12-04).

### Thiết lập một lần
1. Repository phải public.
2. Vào **Settings → Pages → Build and deployment → Source**, chọn **GitHub Actions**.
3. Vào **Settings → Actions → General**, bảo đảm Actions được phép chạy.
4. Không cần secret hay personal access token.

### Deploy tự động
Workflow [.github/workflows/deploy.yml](.github/workflows/deploy.yml) chạy khi push lên `main`, hoặc chạy tay ở tab **Actions → Deploy Jupyter Book → Run workflow**.

1. Job `build`: Ubuntu 24.04, Python 3.11, cài `requirements.txt`, `pip check`, build book, đóng gói `book/_build/html`.
2. Job `deploy`: chỉ chạy khi `build` thành công và đang ở `main`; đưa artifact lên environment `github-pages`.

HTML sinh ra không được commit.

## Cấu trúc
- `book/` - nguồn Jupyter Book (notebook và báo cáo)
- `src/` - hàm Python được notebook import
- `data/` - dữ liệu (không commit)
- `results/` - kết quả nhỏ cần giữ
- `tests/` - kiểm thử
- `docs/` - yêu cầu, kế hoạch, task, tiến độ, quyết định

## Link tài nguyên
- Repository: https://github.com/anhtuan25121/19127615
- GitHub Pages: https://anhtuan25121.github.io/19127615/
- Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/

## Báo cáo tổng hợp

`book/report/report.md` (mục Report của book): bảng so sánh, thảo luận, hạn chế và độ phủ yêu cầu.
