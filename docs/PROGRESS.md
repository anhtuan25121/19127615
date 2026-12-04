# Progress

## Trạng thái hiện tại
T00 hoàn thành. Chưa có preprocessing, dataset hay kết quả thực nghiệm nào.

## Nhật ký
### T00 — 2026-12-04
- Viết PROJECT_PLAN, TASKS, DECISIONS, PROGRESS, README, requirements.txt, cấu hình book tối thiểu.
- Môi trường: chỉ có CPython 3.14.6; không có 3.11, conda, uv; chỉ thấy numpy 2.5.1 trong các package của đồ án; chưa có Jupyter Book.
- `pip install --dry-run` (target CPython 3.11, win_amd64, wheel only): resolve thành công 122 package. Chưa cài, chưa import thử. Environment marker được pip đánh giá theo interpreter đang chạy (3.14) nên phải xác nhận lại trong `.venv` 3.11.
- Book **chưa được build**.

## Blockers
1. Chưa có Python 3.11.
2. Chưa được phê duyệt cài package; Jupyter Book chưa có.
3. Dataset chưa chọn và xác minh.
4. D05 chưa được xác nhận.
5. Repository chưa có commit và remote.

## Task tiếp theo
T01 Environment.
