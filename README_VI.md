# Hướng Dẫn Nhanh Bằng Tiếng Việt — Dự Án NCKH `28102026`

Tài liệu tổng quan chính của toàn bộ dự án đã được hợp nhất tại `README.md`.

## Các tài liệu chuyên đề trong `docs/`
1. **`docs/PIPELINE_RUNBOOK.md`**: Hướng dẫn lệnh chạy từng bước từ kiểm định dữ liệu, tạo đặc trưng kỹ thuật, thu thập 5.965 bản tin CafeF PIT, chạy Walk-Forward ML (`Track A`), Multi-Agent (`M1..M5`), BCTC Point-in-Time (`Track B`), Event Study đến kiểm định thống kê Newey-West & Block Bootstrap.
2. **`docs/OPTIMIZATION_ROADMAP_VI.md`**: Báo cáo phân tích nguyên nhân gốc rễ, các bản vá kỹ thuật ngày 14/12/2026 và bảng đối chiếu kết quả trước – sau tối ưu.
3. **`docs/FINANCIAL_REPORT_COLLECTOR_VI.md`**: Hướng dẫn riêng cho module tự động tìm, tải và kiểm tra chữ ký SHA-256 của PDF Báo cáo tài chính từ trang Quan hệ Nhà đầu tư (IR) của 7 ngân hàng (`download_financial_reports.py`).
4. **`docs/PROJECT_FILE_MAP.md`**: Bản đồ phân loại dữ liệu gốc bất biến (`data/research/`), bằng chứng chất lượng (`outputs/quality/`) và kho lưu trữ bản vá cũ (`archive/patches/`).

## Đẩy dự án lên GitHub (`https://github.com/NamDucDoan121106`)
Kho Git cục bộ đã được khởi tạo sẵn với thông tin tác giả `NamDucDoan121106` và `.gitignore` bảo mật (loại trừ hoàn toàn `.env`, `.venv/`, `migration_v6_env/`, `.cache/`). Tạo một repository mới trên GitHub (ví dụ `vn-banking-llm-agents`) rồi chạy:

```powershell
Set-Location "C:\Users\USER\Downloads\28102026"
git branch -M main
git remote add origin https://github.com/NamDucDoan121106/vn-banking-llm-agents.git
git push -u origin main
```
