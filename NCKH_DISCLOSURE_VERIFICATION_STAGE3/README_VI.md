# NCKH — Bằng chứng ngày công bố BCTC, STAGE 3 (21/11/2026)

## Mục tiêu và giới hạn
Tiếp tục dữ liệu Stage 2 của nghiên cứu dự báo cổ phiếu 7 ngân hàng ACB, BID, CTG, MBB, TCB, VCB, VPB (2024-Q4 → 2026-Q3). Tăng độ bao phủ **bằng chứng ngày phát hành/công bố BCTC** từ nguồn ngân hàng; giữ các rào chắn Point-in-Time (PIT), không làm sạch số liệu không có bằng chứng, không sửa Parquet nguồn.

## Kết quả đã chạy
- Stage 2: **23/56** ngân hàng-quý có bằng chứng ngày công bố; **828/2.016** dòng gắn metadata ngày.
- Stage 3: **31/56** (+8 mới); **1.116/2.016** dòng có metadata ngày. Còn **25/56** ngân hàng-quý chưa xác định ngày.
- **0/2.016 giá trị raw** đủ căn cứ xác minh cho PIT; **PIT BLOCKED**.
- Hai phiên giao dịch 02/11/2026 của BID, MBB từ Stage 2 giữ nguyên; chúng chỉ chứng minh 2 phiên đã quan sát, không xác nhận lịch giao dịch hoàn chỉnh.
- **94 dòng đối chiếu** BID/TCB từ Stage 2 được giữ nguyên; trong đó 13 quan sát `DIRECT_MATCH` là **ứng viên rà soát tiếp**, không phải dữ liệu được tự động xác nhận cho PIT.
- TCB 2024-Q4 (20/01/2025) và TCB 2025-Q4 (20/01/2026) là **ngày công bố BCTC năm đầu tiên được tìm thấy**, nhưng Stage 3 giữ chúng là **ứng viên** để kiểm tra có tương thích với dữ liệu Q4 hay không. Không nhầm với báo cáo năm đã kiểm toán tháng 3.

## 8 ngày mới đã đưa vào register
| Mã | Quý | Ngày | Bằng chứng |
|---|---|---|---|
| TCB | 2025-Q1 | 2025-04-21 | BCTC 3 tháng 2025, ngân hàng ghi ngày phát hành |
| TCB | 2025-Q2 | 2025-07-21 | BCTC 6 tháng 2025, ngân hàng ghi ngày phát hành |
| TCB | 2026-Q1 | 2026-04-21 | BCTC 3 tháng 2026, ngân hàng ghi ngày phát hành |
| TCB | 2026-Q2 | 2026-07-21 | BCTC 6 tháng 2026, ngân hàng ghi ngày phát hành |
| TCB | 2026-Q3 | 2026-10-20 | BCTC 9 tháng 2026, ngân hàng ghi ngày phát hành |
| CTG | 2026-Q1 | 2026-04-28 | Bài CBTT VietinBank 28/04/2026 18:25 trên website |
| CTG | 2026-Q2 | 2026-07-30 | Bài CBTT VietinBank 30/07/2026 18:35 trên website |
| CTG | 2026-Q3 | 2026-10-30 | Bài CBTT VietinBank 30/10/2026 18:17 trên website |

**Nguồn:** TCB: <https://techcombank.com/nha-dau-tu/thong-tin-tai-chinh/bao-cao-tai-chinh-vas>. CTG: URL từng dòng trong `new_official_evidence_stage3.csv`; thông tin ngày/giờ là hiển thị website, múi giờ chưa đối chứng độc lập. Thời gian website không dùng suy luận khả năng tiếp cận thông tin trong phiên giao dịch.

## Nội dung file
- `financial_disclosure_evidence_register_stage3.csv`: toàn bộ 56 ngân hàng-quý; chỉ thay 8 dòng đủ bằng chứng ngày, giữ nguyên mọi bằng chứng cũ.
- `new_official_evidence_stage3.csv`: 8 ngày mới và nguồn.
- `year_end_release_candidates_NOT_PROMOTED.csv`: 2 trường hợp TCB Q4 cần làm rõ.
- `coverage_by_bank_stage3.csv`: thống kê theo 7 mã.
- `remaining_disclosure_review_queue_stage3.csv`: danh sách 25 kỳ còn trống.
- `fundamental_research_metadata_stage3.csv`: 2.016 dòng gắn metadata để **nghiên cứu khám phá**; `available_date` trống và `pit_eligible=False`.
- `financial_value_reconciliation_TRIAGE_stage3.csv`: 94 dòng đối chiếu với ưu tiên rà soát, không tự xác minh giá trị.
- `financial_value_reconciliation_review_stage2_UNCHANGED.csv`: bảng 94 dòng được bảo toàn.
- `execution_summary_stage3.json`: chỉ số tổng kết.
- `stage2_snapshot/`: bản lưu 3 file Stage 2 nguồn để tái lập, không sửa.
- `source_file_sha256.txt`: SHA-256 của 3 file đầu vào Stage 2.
- `build_stage3.py`: tái lập Stage 3 từ snapshot (thư viện chuẩn Python, không cần pandas).
- `test_stage3.py`: 8 bài test về khóa, ngày, PIT, dữ liệu, tính toàn vẹn.
- `apply_stage3_to_parquet.py`: script tùy chọn gắn metadata vào **bản sao** Parquet thật ở thư mục mới. Cần `pandas`, `pyarrow` trong `.venv` của dự án.

## Cách chạy (Windows PowerShell)
Giải nén thư mục `NCKH_DISCLOSURE_VERIFICATION_STAGE3` vào gốc dự án `C:\Users\USER\Downloads\28102026`, hoặc thư mục NCKH hiện tại của bạn.

```powershell
cd C:\Users\USER\Downloads\28102026
.\.venv\Scripts\python.exe -m unittest discover -s .\NCKH_DISCLOSURE_VERIFICATION_STAGE3 -p test_stage3.py -v
```

Kiểm tra kết quả: 8 tests PASS; `execution_summary_stage3.json` ghi `dated_stage3=31`, `raw_rows_dated_stage3=1116`, `pit_status=BLOCKED`.

Nếu muốn tái lập bảng CSV Stage 3 từ snapshot Stage 2 (không cần internet):

```powershell
.\.venv\Scripts\python.exe .\NCKH_DISCLOSURE_VERIFICATION_STAGE3\build_stage3.py
```

Nếu muốn ghép các bằng chứng ngày này vào Parquet nghiên cứu gốc, **chỉ xuất bản sao mới**:

```powershell
.\.venv\Scripts\python.exe .\NCKH_DISCLOSURE_VERIFICATION_STAGE3\apply_stage3_to_parquet.py `
  --source .\data\research\fund_quarterly_unverified.parquet `
  --register .\NCKH_DISCLOSURE_VERIFICATION_STAGE3\financial_disclosure_evidence_register_stage3.csv `
  --output-dir .\outputs\quality\disclosure_stage3
```

**Không chạy `build_fundamental_features.py`/backtest từ file Stage 3 như dữ liệu PIT đã xác minh.** Script này không tự xác định ngày giao dịch hiệu lực hoặc xác nhận số liệu báo cáo. Nếu chạy ghép lại, hãy chọn output folder mới để tránh ghi đè.

## Gợi ý Stage 4 — ưu tiên quan trọng hơn việc thêm ngày bằng mọi giá
1. Kiểm tra 13 quan sát `DIRECT_MATCH` trong `financial_value_reconciliation_TRIAGE_stage3.csv`: xác nhận raw `item_code`, VNĐ → triệu đồng, `report_basis=CONSOLIDATED`, period scope, nguồn raw và source PDF có đúng khớp. Mỗi metric phải kiểm tra riêng, không cấp phép toàn bộ 2.016 dòng.
2. Tách metric snapshot của Balance Sheet và metric flow (QTD/YTD) của Income Statement; không cộng bốn quý đối với Tổng tài sản.
3. Xác minh ngày/giờ công bố và phiên giao dịch đầu tiên hợp lệ từ lịch HOSE độc lập; chỉ 2 phiên đã có từ Stage 2.
4. Sau khi hoàn tất **cả** ngày, nguồn/giá trị, report basis, lịch phiên và phương pháp gắn first usable session, mới cân nhắc PIT feature per row; thực hiện backtest walk-forward tránh look-ahead bias.
5. Thu thập ngày còn thiếu trước ở ACB (8), MBB (4), CTG (4), BID (3), VPB (3), TCB (2), VCB (1), nếu có nguồn primary cụ thể.
