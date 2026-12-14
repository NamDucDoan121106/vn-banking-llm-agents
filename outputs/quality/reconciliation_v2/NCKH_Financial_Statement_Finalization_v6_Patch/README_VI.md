# NCKH Financial Statement Finalization V6

## V6 xử lý vấn đề gì?

V5 đã so sánh số Q3 độc lập (`Q3_STANDALONE`) và số lũy kế 9 tháng (`YTD_9M`) với cùng một dòng raw quý Q3. Điều đó có thể tạo ra `VALUE_MISMATCH` giả do so sánh sai phạm vi kỳ.

V6 tách rõ:

- Bảng cân đối tại 30/09/2025: lấy snapshot `2025-Q3`, không cộng các quý.
- Kết quả kinh doanh Q3 độc lập: so với đúng kỳ `2025-Q3`.
- Kết quả kinh doanh 9 tháng: tính ứng viên `Q1 + Q2 + Q3` cùng năm rồi so với số YTD trên báo cáo chính thức.
- Kỳ so sánh Q3/2024 và 9T/2024: chỉ so sánh khi các kỳ raw tương ứng còn tồn tại; thiếu kỳ được ghi thành thiếu dữ liệu lịch sử, không gọi nhầm là sai số.
- Không tự map các chỉ tiêu không có mã tương ứng trong catalog 36 chỉ tiêu.
- Đưa ra basis candidate nếu nhiều chỉ tiêu độc lập cùng khớp với một loại báo cáo; đây chỉ là suy luận từ số liệu, không thay thế metadata `report_basis`.

Theo tài liệu VNStock, `period="quarter"` trả dữ liệu theo từng kỳ quý, dạng dài có cột `period`, `id`, `unit`, `value`. Tuy vậy, V6 vẫn gọi tổng Q1-Q3 là **candidate aggregation** và yêu cầu đối chiếu với BCTC trước khi chấp nhận.

## Cài vào project

Giải nén ZIP. Copy file `finalize_financial_statement_reconciliation_v6.py` vào thư mục gốc:

```text
C:\Users\USER\Downloads\28102026\
```

Không cần copy đè script V5. Giữ nguyên `final_v5` để làm mốc.

## Chạy trong PowerShell

```powershell
.\.venv\Scripts\python.exe .\finalize_financial_statement_reconciliation_v6.py `
  --input-dir .\outputs\quality\reconciliation_v2\final_v5 `
  --fundamental-parquet .\data\research\fund_quarterly_unverified.parquet `
  --catalog-file .\outputs\quality\fundamental_item_catalog.csv `
  --output-dir .\outputs\quality\reconciliation_v2\final_v6
```

Nếu thư mục `final_v5` không có hoặc cần chạy từ baseline V4, thay `--input-dir` bằng thư mục chứa `financial_statement_source_verified_observations_v4.csv`.

## File kết quả

| File | Nội dung |
|---|---|
| `financial_statement_alignment_v6.csv` | Chi tiết từng quan sát, kỳ raw yêu cầu, kỳ raw tìm thấy, raw value, đơn vị và chênh lệch |
| `financial_statement_alignment_summary_v6.csv` | Tổng hợp theo ticker, basis, metric và trạng thái |
| `financial_statement_basis_diagnostic_v6.csv` | Basis candidate dựa trên nhiều numeric matches; không phải metadata gốc |
| `financial_statement_raw_schema_audit_v6.csv` | Kỳ hiện có, độ phủ chỉ tiêu và khóa trùng trong raw data |
| `financial_statement_mapping_gaps_v6.csv` | Chỉ tiêu không có mapping an toàn trong catalog hiện tại |
| `financial_statement_promotion_gate_v6.csv` | Quyết định promote/block cho từng quan sát |
| `financial_statement_final_report_v6.md` | Báo cáo tổng kết |
| `financial_statement_finalization_manifest_v6.json` | Manifest tái lập |

## Kiểm thử

V6 đi kèm 4 unit tests cho:

1. Quy tắc period scope Q3, 9M và bảng cân đối.
2. Quy đổi VND sang triệu VND.
3. Cộng Q1-Q3 cho 9M thay vì so với riêng Q3.
4. Thiếu một kỳ cấu thành thì trả `INCOMPLETE_Q1_Q3_INPUTS_FOR_YTD`, không gọi là numeric mismatch.

Chạy:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\_v6_patch\tests -v
```

Nếu bạn copy thư mục `tests` cùng script vào root, có thể dùng đường dẫn tests tương ứng.

## Giới hạn quan trọng

- V6 không tự sửa bất kỳ dữ liệu Parquet nguồn nào.
- Chỉ tiêu có `mapping_confidence=LOW` không đủ điều kiện promote.
- Numeric match không chứng minh raw source đang là CONSOLIDATED hay SEPARATE nếu raw schema không có trường basis.
- Ngày công bố ở cấp ngày không tự cung cấp giờ công bố; cần dùng chính sách PIT bảo thủ và lịch phiên thực tế.
- Không đưa `announce_date`/`available_date` giả định vào file nghiên cứu gốc.

## Nguồn tài liệu về cấu trúc VNStock

- https://www.vnstocks.com/docs/vnstock/co-ban-fundamental
- https://www.vnstocks.com/docs/vnstock/vnstock-data-v3/fundamental-layer-v3
