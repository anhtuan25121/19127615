# Data Preprocessing — Time Series và Image

- Môn học: CSC14004 — Data Mining and Applications
- Sinh viên: Nguyễn Anh Tuấn
- MSSV: 19127615

## Nội dung
- Part A: Time Series Preprocessing
- Part B: Image Data Preprocessing

Đồ án đang ở giai đoạn khởi tạo, chưa có kết quả thực nghiệm.

## Dataset
Chi tiết, hướng dẫn tải lại và hạn chế: [docs/DATASETS.md](docs/DATASETS.md). Dữ liệu đầy đủ chưa được tải.

| Phần | Dataset | Mô tả | License / điều kiện | Link |
|---|---|---|---|---|
| A | NASA POWER Daily, Delhi (28.6139, 77.209) | 2015-01-01 → 2025-12-31, `LST`; target `T2M`; thêm `T2M_MAX`, `T2M_MIN`, `RH2M`, `PS`, `WS2M`, `PRECTOTCORR`; reanalysis, không phải trạm đo | Ghi nguồn theo NASA POWER | [API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/), dự phòng: [Hugging Face](https://huggingface.co/datasets/EduDevCommons/global-city-climate-daily) |
| B | PlantVillage, 10 lớp Tomato (`geraldmc/plantvillage-full` @ `f808f27`) | 18,160 ảnh RGB 256×256 | CC BY-SA 3.0 (mirror khai CC0-1.0) | [Hugging Face](https://huggingface.co/datasets/geraldmc/plantvillage-full), [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) |

**Ghi nguồn Part A:** The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division. Version API và ngày truy cập sẽ được ghi khi tải dữ liệu.

**Ghi nguồn Part B (CC BY-SA 3.0):** Hughes & Salathé (2015), arXiv:1511.08060; Mohanty, Hughes & Salathé (2016), *Frontiers in Plant Science*, 7, 1419. Ảnh dẫn xuất trong book là ảnh đã biến đổi, dùng cùng license.

Dữ liệu thô không được đưa vào Git.

## Cài đặt
Cần Python 3.11. Trên Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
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

URL dự kiến: https://anhtuan25121.github.io/19127615/ (**chưa xác minh**, chưa deploy thành công).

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
- `book/` — nguồn Jupyter Book (notebook và báo cáo)
- `src/` — hàm Python được notebook import
- `data/` — dữ liệu (không commit)
- `results/` — kết quả nhỏ cần giữ
- `tests/` — kiểm thử
- `docs/` — yêu cầu, kế hoạch, task, tiến độ, quyết định

## Link tài nguyên
- Repository: https://github.com/anhtuan25121/19127615
- GitHub Pages (dự kiến, chưa xác minh): https://anhtuan25121.github.io/19127615/
- Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/
