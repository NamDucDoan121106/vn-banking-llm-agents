# NCKH – Bằng chứng công bố BCTC, đợt 2 (19/11/2026)

## Kết quả có bằng chứng
- 56 tổ hợp ngân hàng × quý trong 2024-Q4 đến 2026-Q3. **23/56** có bằng chứng ngày công bố từ ngân hàng (so với 18 trước đó); **33/56** còn thiếu.
- VPB: mới thêm 2025-Q1 (22/04/2025), 2025-Q2 (22/07/2025), 2026-Q1 (17/04/2026), 2026-Q2 (17/07/2026), 2026-Q3 (19/10/2026). Trang chính thức có hiển thị giờ nhưng chưa xác nhận múi giờ; **không dùng để giả định thông tin khả dụng trong phiên**.
- BID và MBB 2026-Q3: ngày công bố đã có từ bản trước, và giao dịch **02/11/2026** được kiểm chứng từ nguồn giá độc lập với file OHLCV nghiên cứu (VCBS đối với BID, Stockbiz đối với MBB). Điều này xác nhận riêng 2 phiên, **không tương đương kiểm tra toàn bộ lịch HOSE**.
- 16 ngày ứng viên cũ vẫn giữ là `OHLCV_CANDIDATE_NOT_INDEPENDENTLY_VERIFIED` nếu chưa có đối chứng ngoài; không cấp `calendar_exchange_verified=True` cho chúng.
- ACB: trang ngân hàng có báo cáo nhưng không chứng thực được ngày đăng từng quý trong đợt này. Tránh nhầm công ty chứng khoán ACBS với ngân hàng ACB.
- VPB 2024-Q4: thông tin **BCTC kiểm toán cả năm 2024 công bố 10/03/2025** không được dùng thay cho ngày **BCTC Q4/2024 lần đầu**.

## Xác minh số liệu Fundamental
- File `financial_value_reconciliation_review_stage2.csv` bảo toàn 94 quan sát và kết luận đối chiếu của V7. **Đây không phải bằng chứng xác minh lại 2.016 giá trị raw**. Một số đối chiếu chỉ chứng minh nhầm basis hoặc khác quy ước dấu; chưa đủ để promote cả dataset.
- `fundamental_research_metadata_stage2.csv` là bản ghép 2.016 dòng để kiểm tra, không được đưa vào PIT.
- Không tự gán 4 mã raw còn thiếu và không sửa Parquet nguồn.

## Thư mục kết quả
- `financial_disclosure_evidence_register_stage2.csv`: bằng chứng ngày công bố cho 56 tổ hợp.
- `fundamental_research_metadata_stage2.csv`: metadata ghép với 2.016 dòng từ bản CSV raw được trích xuất từ Parquet đã tải.
- `coverage_by_bank_stage2.csv`: bảng tiến độ theo ngân hàng.
- `financial_value_reconciliation_review_stage2.csv`: 94 dòng đối chiếu có provenance, vẫn giữ trạng thái chưa dùng PIT.
- `source_index_stage2.csv`: URL nguồn để kiểm toán lại.
- `apply_stage2.py`: script độc lập để ghép dữ liệu vào **Parquet thật** bằng `.venv` của project.
- `test_stage2.py`: 6 test cho cấu trúc và cổng PIT.

## Chạy trên Windows
Giải nén `NCKH_DISCLOSURE_VERIFICATION_STAGE2.zip` trong `C:\Users\USER\Downloads\28102026`. Vào thư mục đó, dùng:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s . -p "test_stage2.py" -v
..\.venv\Scripts\python.exe .\apply_stage2.py `
  --source ..\data\research\fund_quarterly_unverified.parquet `
  --register .\financial_disclosure_evidence_register_stage2.csv `
  --output-dir ..\outputs\quality\disclosure_stage2
```

Nếu ZIP giải nén lồng 1 cấp thư mục, tìm `apply_stage2.py` bằng `Get-ChildItem -Recurse` rồi chuyển đến đúng thư mục đó trước khi chạy.

**Cảnh báo:** `model_first_session_conservative` là ứng viên nếu không có xác minh độc lập; **không phải** `available_date` đã chứng nhận. Chỉ cân nhắc PIT sau khi xác minh metric + report basis + reporting scope + lịch/giờ công bố + hiệu lực giá.
