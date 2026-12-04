# Progress

## Trạng thái hiện tại
T00, T01 (kỹ thuật), T02 hoàn thành; T03 hoàn thành một phần (chờ deploy). Chưa tải trọn dataset, chưa có preprocessing hay kết quả thực nghiệm nào.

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

## Câu hỏi bên ngoài còn mở
1. Giảng viên có chấp nhận thư viện ngoài danh sách đề bài không (D05)?

## Việc chuyển sang task sau
- T04: tải đầy đủ (đã duyệt), kiểm tra toàn bộ, ghi checksum, cài và pin `pyarrow`.
- T20/T21: pHash, group split; rủi ro leakage còn lại do thiếu leaf ID.

## Task tiếp theo
Hoàn tất T03: bật Pages (Source: GitHub Actions), commit, push, kiểm tra workflow và trang public rồi mới tick. Sau đó T04.
