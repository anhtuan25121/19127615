# Data Preprocessing — Time Series và Image

- Môn học: CSC14004 — Data Mining and Applications
- Sinh viên: Nguyễn Anh Tuấn
- MSSV: 19127615

## Nội dung
- Part A: Time Series Preprocessing
- Part B: Image Data Preprocessing

Đồ án đang ở giai đoạn khởi tạo, chưa có kết quả thực nghiệm.

## Dataset
| Phần | Dự kiến | Link |
|---|---|---|
| A | Thời tiết đa biến theo ngày, ≥ 2 năm | Chưa xác định |
| B | Ảnh bệnh lá cây, ≥ 5 lớp, ≥ 5000 ảnh | Chưa xác định |

Dữ liệu thô không được đưa vào Git.

## Cài đặt
Cần Python 3.11. Trên Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Build book

```powershell
jupyter-book build book
```

Kết quả nằm ở `book/_build/html/index.html`. Các lệnh trên chưa được kiểm chứng trong dự án này.

## Cấu trúc
- `book/` — nguồn Jupyter Book (notebook và báo cáo)
- `src/` — hàm Python được notebook import
- `data/` — dữ liệu (không commit)
- `results/` — kết quả nhỏ cần giữ
- `tests/` — kiểm thử
- `docs/` — yêu cầu, kế hoạch, task, tiến độ, quyết định

## Link tài nguyên
- GitHub Pages: chưa deploy
- Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/
