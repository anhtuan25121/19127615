# Progress

## Trạng thái hiện tại
T00–T04 và T10 hoàn thành (T01 về kỹ thuật). Hai dataset đã tải và kiểm tra; đã có EDA A1, chưa có preprocessing.

## Nhật ký
### T00 — 2026-12-04
- Viết PROJECT_PLAN, TASKS, DECISIONS, PROGRESS, README, requirements.txt, cấu hình book tối thiểu.
- Môi trường: chỉ có CPython 3.14.6; không có 3.11, conda, uv; chỉ thấy numpy 2.5.1 trong các package của đồ án; chưa có Jupyter Book.
- `pip install --dry-run` (target CPython 3.11, win_amd64, wheel only): resolve thành công 122 package. Chưa cài, chưa import thử. Environment marker được pip đánh giá theo interpreter đang chạy (3.14) nên phải xác nhận lại trong `.venv` 3.11.
- Book **chưa được build**.

### T01 — 2026-12-04 (cập nhật trạng thái, không cài lại)
- Kiểm tra trực tiếp: `.venv` Python 3.11.9; `pip check`: "No broken requirements found"; commit `5e7b7dc`, `main` đồng bộ `origin` (github.com/anhtuan25121/19127615); `book/_build/html/index.html` tồn tại.
- Theo sinh viên báo (không build lại): book build thành công và mở được cục bộ.
- **Hoàn thành về kỹ thuật** dựa trên lần build book cục bộ thành công. `scikit-image`, `ImageHash`, `arch` được sinh viên duyệt tạm; xác nhận của giảng viên (D05) vẫn là câu hỏi bên ngoài còn mở.
- Ghi chú build trong README đã cập nhật; ghi chú "NOT yet installed" ở đầu requirements.txt đã cũ, chưa sửa (sửa ở T04 khi pin `pyarrow`).

### T02 — 2026-12-04
- So sánh 3 ứng viên mỗi phần, xem `docs/DATASETS.md`. Cập nhật README, DECISIONS (D11–D15).
- Đề xuất: A = NASA POWER Delhi (4018 ngày, kiểm tra trên đúng lát dữ liệu Delhi ~0.9 MB); B = PlantVillage Tomato (18,160 ảnh, 10 lớp, theo thống kê HF và ảnh mẫu).
- Không tải trọn dataset ứng viên, không cài package, không commit.
- Chưa tick T02: chờ phê duyệt lựa chọn.
- Ghi chú: yêu cầu đầu phiên gọi việc này là "T01"; theo `docs/TASKS.md` đây là T02.

### T02 phê duyệt — 2026-12-04
- Sinh viên duyệt: A = NASA POWER Delhi 2015–2025, target `T2M`; B = PlantVillage 10 lớp Tomato.
- NASA POWER API chính thức: 7 biến và đơn vị đã kiểm tra; với `LST` khớp bản HF trên 30 ngày mẫu. Dùng API làm nguồn chính.
- Đã đọc hướng dẫn ghi nguồn POWER; ghi hướng dẫn tải lại trong `docs/DATASETS.md`.
- Hai URL parquet theo revision đã pin mở được (đọc 4 byte mỗi file).
- Tick T02. Không tải trọn dataset, không cài package, không commit/push.

### T03 — 2026-12-04 (một phần: chờ deploy)
- Tạo `.github/workflows/deploy.yml`; sửa `_config.yml` (copyright 2026, `force`); `.gitignore` loại toàn bộ `data/`; cập nhật README và chú thích đầu `requirements.txt`.
- Đã kiểm tra cục bộ: YAML hợp lệ theo JSON schema `github-workflow`; `pip check` sạch; clean build `-W --keep-going` exit 0; có `index.html`, footer ghi 2026.
- Thử trên book tạm: notebook lỗi → exit 0 nếu không có `-W`, exit 1 với `force` + `-W`.
- Linux: `pip install --dry-run` (cp311 manylinux, chỉ wheel) resolve thành công. Environment marker được đánh giá theo Windows, nên chỉ CI thật mới xác nhận đầy đủ.
- GitHub API: repository public, `has_pages: false`; URL Pages trả 404.
- Chưa có: commit, push, bật Pages, lần chạy Actions, trang public.
- Ghi chú: `requirements.txt` chỉ pin package trực tiếp, chưa pin dependency gián tiếp (xem lại ở T31).

### T03 hoàn tất — 2026-12-04
- Commit `f7715d4`: workflow "Deploy Jupyter Book" `completed / success` ([run](https://github.com/anhtuan25121/19127615/actions/runs/47366415974), kiểm tra qua GitHub API).
- https://anhtuan25121.github.io/19127615/ trả HTTP 200 khi truy cập ẩn danh.

### T04 — 2026-12-04
- Tạo `src/config.py`, `src/data_loader.py`, `src/__init__.py`, `tests/test_data_loader.py`, `pytest.ini`; cài và pin `pyarrow==26.0.1`.
- `pytest`: 15 passed (fixture cục bộ, chặn mạng). `pip check` sạch. Clean build book `-W` exit 0.
- Chuẩn bị FULL thật: A = 4018 ngày; B = 18,160 ảnh hợp lệ, 10 lớp (chi tiết trong `docs/DATASETS.md`).
- Từ cache rỗng, hai phần được chạy bằng `--only timeseries` rồi `--only images`; lệnh mặc định (cả hai) chạy lại sau đó dùng cache, 4 giây, không tải lại.
- Kiểm tra độc lập: 18,160 file, 0 sai SHA-256, không còn file `.part`/`.corrupt`.
- `data/` bị Git bỏ qua. Chưa commit, chưa push; CI chưa chạy với `pyarrow` (đã xác nhận PyPI có wheel cp311 manylinux).

### T04 rà soát lại — 2026-12-04
- FULL mode giờ bắt buộc đủ 10 lớp đã duyệt; chạy lại trên cache: 18,160 ảnh hợp lệ, 0 lỗi, `downloaded_now: []`, `reused_extraction: true`.

### T10 — 2026-12-04 (yêu cầu A1; TECH3, TECH4, SUB6)
- Tạo `src/timeseries/eda.py`, `tests/test_timeseries_eda.py`, `book/timeseries/a1_eda.ipynb`; thêm vào `_toc.yml`.
- Kết quả thật: n = 4018; `T2M` mean 25.342, std 7.667, min 7.48, median 27.04, max 41.23 °C.
- max_lag = int(min(36.040, 803.6)) = 36. ACF significant 36/36 (lag 1: 0.987; lag 36: 0.702). PACF |phi| ≥ 0.1 ở lag 1, 2, 3.
- ACF dài: đáy lag 183 (-0.748), đỉnh lag 363 (0.845).
- Rolling 7/30/90 trailing: rolling std trung bình 1.222 / 2.010 / 3.730 °C.
- `pytest`: 21 passed. Notebook chạy trên kernel mới; book build `-W` exit 0; 9 hình; SHA-256 file gốc không đổi.
- Chưa commit/push; chương này chưa chạy trên CI.

## Câu hỏi bên ngoài còn mở
1. Giảng viên có chấp nhận thư viện ngoài danh sách đề bài không (D05)?

## Việc chuyển sang task sau
- T10 trở đi: notebook dùng dữ liệu sẽ khiến CI phải tải dữ liệu (force execution); cần quyết định trước khi đưa notebook ảnh vào `_toc.yml` (855 MB mỗi lần build).
- T20/T21: pHash, group split; `Target_Spot` và `Tomato_mosaic_virus` không có nhóm lá thật.

## Task tiếp theo
T11 Imputation (A2).
