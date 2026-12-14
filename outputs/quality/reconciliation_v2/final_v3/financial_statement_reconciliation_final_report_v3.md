# Hoàn tất đối chiếu báo cáo tài chính - Final v3 (Q3/2025)

## 1. Phạm vi

Lớp xác minh nguồn chính thức bao phủ 3 báo cáo: BID riêng lẻ, TCB hợp nhất và TCB riêng lẻ. BID hợp nhất vẫn chỉ là ứng viên OCR, chưa được xác minh bằng báo cáo hợp nhất chính thức.
Đơn vị toàn bộ số tiền: triệu VND. Bảng cân đối kế toán là số tại ngày 30/09/2025. Báo cáo kết quả kinh doanh tách riêng 4 cột: Q3/2025, Q3/2024, 9T/2025 và 9T/2024.

## 2. Kết quả cuối

- Quan sát lấy từ PDF ngân hàng chính thức: **67** (đúng 67 dòng).
- Ứng viên chỉ tiêu trong review queue được thay bằng giá trị PDF chính thức: **27**; còn mở: **7**.
- Mục kiểm tra kế toán trong review queue đã được xác minh: **3**; còn mở: **2**.
- Tổng kiểm tra reconciliation: **9**; PASS có nguồn chính thức: **6**; PASS chỉ dựa trên số học OCR: **1**; còn mở: **2**.

## 3. Các lỗi trích xuất đã được xử lý

1. TCB hợp nhất: dòng lợi nhuận thuộc cổ đông ngân hàng có 4 cột. Giá trị OCR `18,151,863` là 9T/2024, không phải 9T/2025. Giá trị 9T/2025 theo PDF chính thức là `18,614,668`.
2. TCB riêng lẻ: LNST Q3/2025 theo PDF là `4,888,049`, không phải OCR `4,868,049`. LNST 9T/2025 là `14,772,701`; `16,995,680` là số so sánh 9T/2024.
3. BID riêng lẻ: các chỉ tiêu thu nhập được lưu theo đúng bốn cột Q3/2025, Q3/2024, 9T/2025, 9T/2024; không dùng chuỗi OCR bị lỗi dấu phân cách để điền số.

## 4. Kết quả theo báo cáo

| Mã | Cơ sở báo cáo | Quan sát nguồn chính thức | Ứng viên được xác minh | Check PASS có nguồn | Check còn mở | Trạng thái dữ liệu |
|---|---|---:|---:|---:|---:|---|
| BID | SEPARATE | 19 | 6/6 | 2 | 0 | Chưa promote |
| TCB | CONSOLIDATED | 28 | 13/13 | 2 | 0 | Chưa promote |
| TCB | SEPARATE | 20 | 8/8 | 2 | 0 | Chưa promote |
| BID | CONSOLIDATED | 0 | 0/7 | 0 | 2 | Chưa promote |

## 5. Những phần chưa được phép kết luận

- BID hợp nhất còn 7 ứng viên OCR và 2 kiểm tra chưa có dữ liệu xác minh chính thức. Không được lấy số từ báo cáo BID riêng lẻ để thay thế cho báo cáo hợp nhất.
- Kiểm tra tổng tài sản của BID hợp nhất đang khớp số học OCR, nhưng chưa có xác minh độc lập từ PDF hợp nhất; không tính là source-verified PASS.
- Ngày ký báo cáo/ngày thông báo công bố không mặc nhiên là thời điểm dữ liệu được website công khai. Cần ghép với `available_date` trong disclosure-date ledger trước khi dùng làm đặc trưng point-in-time.
- 67 quan sát chỉ bao phủ các chỉ tiêu liệt kê cho Q3/2025. Không có nghĩa là toàn bộ BCTC, lưu chuyển tiền tệ hoặc các kỳ khác đã được kiểm tra.
- Không có dòng nào được tự động ghi vào Parquet nghiên cứu/production.

## 6. Bước kế tiếp an toàn

Dùng `financial_statement_source_verified_observations_v3.csv` như một lớp nguồn đã xác minh riêng. Sau đó ghép `available_date`, đối chiếu basis và các chỉ tiêu với dữ liệu fundamental raw, rồi yêu cầu phê duyệt thủ công trước khi tạo feature hoặc ghi vào Parquet chính.

## 7. Tài liệu nguồn chính thức

- BIDV - BCTC riêng lẻ Q3/2025: https://bidv.com.vn/wps/wcm/connect/145737da-3936-46cf-9f8a-c69230b2b146/20251030%2B-%2BBID%2B-%2BInterim%2BSeparate%2BFinancial%2BStatements%2BQuarter%2BIII%2B2025.pdf?CACHEID=ROOTWORKSPACE-145737da-3936-46cf-9f8a-c69230b2b146-pEUq0zx&MOD=AJPERES
- Techcombank - BCTC hợp nhất Q3/2025: https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-consolidated-financial-statements-3q25-searchable.pdf
- Techcombank - BCTC riêng lẻ Q3/2025: https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-separate-financial-statements-3q25-searchable.pdf
