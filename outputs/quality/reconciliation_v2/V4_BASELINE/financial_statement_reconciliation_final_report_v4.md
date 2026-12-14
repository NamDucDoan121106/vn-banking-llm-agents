# FINAL V4 - Financial Statement Reconciliation Q3/2025

## Kết quả đóng review queue

- Source observations: **94** (67 observations từ v3 + 27 observations BID hợp nhất).
- Metric candidates verified: **34/34**.
- Reconciliation review items closed: **39/39**.
- Source-verified accounting checks: **12/12**.
- Accounting identity tests: **12/12 PASS**.
- Open review items: **0**.

## BID consolidated đã bổ sung

Đã xác minh 7 metric candidates từ tài liệu BIDV Q3/2025: total assets, total equity, total liabilities and equity, net customer loans, net interest income, profit after tax và profit before tax. Đồng thời bổ sung gross loans, loan provision, customer deposits, NCI và parent profit để hoàn tất 3 lớp đối chiếu (balance, loan bridge, PAT attribution Q3/9M).

## Giới hạn nguồn và point-in-time

Bản consolidated BIDV được truy xuất qua bản lưu trữ Vietstock. Trang đầu tài liệu mang mã công bố 9370/BIDV-TK&QHCD, ngày 30/10/2025, và nói báo cáo đã được công bố trên website BIDV cùng ngày. V4 ghi provenance là `BIDV_ISSUED_DISCLOSURE_PDF_ARCHIVE_COPY`, không giả định file tải từ host BIDV. Đối chiếu byte-level SHA-256 với PDF local cần chạy riêng nếu muốn xác nhận hai bản giống hệt.

Đối chiếu tài chính trong phạm vi review queue đã khép lại; tuy nhiên **chưa promote Parquet**. Trước khi đưa vào mô hình cần kiểm tra `available_date`, basis, map metric-code với raw fundamental, đơn vị và kỳ báo cáo. BIDV có ngày website publication theo disclosure notice; Techcombank hiện chỉ xác minh được ngày ký báo cáo, chưa xác minh timestamp website.

## Nguyên tắc dữ liệu

- Không thay PDF/OCR gốc hoặc raw fundamental.
- Không dùng số liệu consolidated thay cho separate hoặc ngược lại.
- Không suy diễn một dòng total liabilities không được trình bày riêng ở bảng BIDV hợp nhất; chỉ so tổng tài sản với dòng tổng nợ phải trả và vốn chủ sở hữu.
- Tất cả giá trị tiền tệ trong observations là triệu VND; scope Q3 standalone và 9M YTD được giữ riêng.
