# NCKH - Stage 4: Xác minh giá trị Fundamental, vẫn chặn PIT

**Ngày cập nhật:** 25/11/2026. Nguồn kế thừa: Stage3 (56 tổ hợp của 7 ngân hàng và 8 quý, 2.016 dòng Fundamental). Đây là bản cập nhật **thêm vào** dự án hiện tại, không thay thế hoặc ghi đè raw Parquet.

## Đã làm được gì

- Xác minh **13 hình trị số** từ báo cáo hợp nhất Q3/2025 BID, TCB và kiểm tra ánh xạ theo `ticker + fiscal_period + statement_type + item_code`, đơn vị VND → triệu VND, và cột quý 3 / snapshot phù hợp.
- Các giá trị PDF đều khớp giá trị thô VNStock của 13 chỉ tiêu sau chuẩn hóa (13/13). Đối chiếu TCB dùng PDF chính thức do ngân hàng lưu trữ (7); BID dùng bản lưu báo cáo do ngân hàng phát hành trên Vietstock (6).
- Kiểm tra **6 phương trình kế toán nội bộ** (3 kiểm tra cho mỗi BID, TCB), tất cả khớp về mặt số học. Kiểm tra nội bộ không chứng minh xuất xứ từng số liệu.
- Bảo toàn **94** dòng đối chiếu giai đoạn trước. Còn **81 dòng** không được nâng lên mức "figure checked".
- Giữ **2.016 dòng raw**, trong đó **1.116 dòng** có *metadata* ngày công bố của 31/56 tổ hợp bank-quarter.
- **0/2.016** giá trị đủ chứng nhận PIT. `PIT=BLOCKED` vì thiếu metadata nguyên gốc `report_basis`, lịch sử bản feed VNStock, phiên giao dịch hiệu lực đáng tin cậy.
- Script Parquet mới xuất thư mục `run_001`, `run_002`, ... mỗi lần chạy; tránh lỗi `FileExistsError` của Stage3; không ghi đè.
- **13 unit tests** bao gồm phát hiện bị sửa số gốc, bị bật cờ PIT trái phép, và hai lần xuất folder Parquet độc lập (kỹ thuật mô phỏng adapter khi không có pyarrow).

## Cài vào dự án cũ

Giải nén ZIP để thư mục `NCKH_FUNDAMENTAL_VERIFICATION_STAGE4` nằm trực tiếp dưới:

`C:\Users\USER\Downloads\28102026\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4`

Giữ nguyên `data/research/fund_quarterly_unverified.parquet`, `.venv` và thư mục Stage 3 cũ.

## Chạy nhanh bằng một lệnh trên PowerShell

Mở Terminal VS Code ở thư mục `28102026` rồi chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4\RUN_STAGE4.ps1
```

Lệnh trên thực hiện: build dữ liệu kiểm định → 13 tests → xuất bản Parquet mới vào `outputs\quality\fundamental_stage4\run_001` (nếu đã tồn tại, tự chuyển `run_002`...).

Nếu máy thiếu package cần cho Parquet, cài trực tiếp vào **.venv dự án**, không phải Python hệ thống:

```powershell
.\.venv\Scripts\python.exe -m pip install pandas pyarrow
```

Nếu chưa muốn ghép Parquet hoặc chỉ chạy kiểm định CSV:

```powershell
powershell -ExecutionPolicy Bypass -File .\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4\RUN_STAGE4.ps1 -SkipParquet
```

Nếu file Parquet gốc không ở đường dẫn mặc định, dùng `-ParquetPath`.

## Chạy từng bước

```powershell
cd C:\Users\USER\Downloads\28102026
.\.venv\Scripts\python.exe .\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4\build_stage4.py
.\.venv\Scripts\python.exe -m unittest discover -s .\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4 -p test_stage4.py -v
.\.venv\Scripts\python.exe .\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4\apply_stage4_to_parquet.py `
  --source .\data\research\fund_quarterly_unverified.parquet `
  --audit-csv .\NCKH_FUNDAMENTAL_VERIFICATION_STAGE4\outputs\fundamental_research_stage4_EXPLORATORY_ONLY.csv `
  --output-root .\outputs\quality\fundamental_stage4
```

## Thư mục đầu ra

`outputs/document_figure_to_raw_audit_stage4.csv` – 13 phép đối chiếu PDF ↔ raw (không cấp quyền PIT).

`outputs/financial_value_reconciliation_stage4.csv` – 94 đối chiếu gắn trạng thái Stage4.

`outputs/unresolved_reconciliation_queue_stage4.csv` – 81 đối chiếu chưa chứng thực đầy đủ.

`outputs/internal_accounting_controls_stage4.csv` – 6 phép kiểm tra toán học.

`outputs/review_raw_source_provenance_13_candidates.csv` – checklist cần điền bằng chứng nguồn VNStock và timestamp cho 13 giá trị; để trống những gì chưa xác minh, không tự đánh dấu.

`outputs/fundamental_research_stage4_EXPLORATORY_ONLY.csv` – 2.016 dòng gắn metadata Stage4; toàn bộ cờ PIT vẫn false.

`outputs/coverage_by_bank_stage4.csv` – tổng hợp theo ngân hàng.

`outputs/execution_summary_stage4.json` – thống kê giai đoạn.

`outputs/OUTPUT_SHA256.json` – SHA-256 nội dung kết quả.

`SOURCE_EVIDENCE.md` – nguồn tài liệu và vị trí số trên trang PDF để kiểm toán bằng tay.

## Điều kiện trước khi bước vào Stage 5/backtest

1. Khôi phục bằng chứng *nguồn thô* VNStock: phương thức API, mã metric, tên báo cáo, `CONSOLIDATED`/`SEPARATE`, bản snapshot, retrieval timestamp, revision history. Nếu không có lịch sử feed đáng tin, nên tạo Fundamental PIT mới dựa trên bản báo cáo gốc và thời điểm công bố, không coi dữ liệu hiện nay là lịch sử PIT.
2. Ghi đúng quarterly scope: tài sản/vốn là stock cuối kỳ, lợi nhuận Q3 là QTD; không dùng lũy kế 9 tháng thay QTD.
3. Kiểm chứng từng ngày công bố, giờ và múi giờ từ nguồn phù hợp, sau đó kết hợp phiên giao dịch độc lập HOSE; không lấy session đầu tiên quan sát được trong OHLCV làm chứng nhận lịch.
4. Chỉ cấp cờ `value_verified`/`pit_eligible` **theo từng hàng** sau khi hoàn tất các điều kiện và lưu link/hash minh chứng; không bật hàng loạt.
5. Huấn luyện walk-forward, train/test chia theo thời gian, không dùng dữ liệu công bố sau timestamp dự báo.

**Cảnh báo nghiên cứu:** Stage4 nâng chất lượng kiểm toán số liệu, chưa mở khóa PIT. File Parquet tạo ra phải giữ hậu tố `EXPLORATORY_ONLY` và không được cấp cho mô hình backtest có tuyên bố không look-ahead bias.
