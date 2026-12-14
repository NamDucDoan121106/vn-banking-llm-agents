STAGE 4A — P1, 29/11/2026
Script run_stage4.py đi kèm. Kết quả này chạy CSV-only, không đọc được Parquet vì thiếu pyarrow.
13/13 khớp giá trị BCTC (TCB: 7 kiểm tra hình PDF; BID: 6 kiểm tra văn bản trích xuất từ PDF chính thức, chưa xem ảnh do giới hạn kích thước). 2 phiên mới có bằng chứng Stockbiz. Không xác minh vintage VNStock, không xác minh đầy đủ lịch HOSE, không cấp quyền PIT.
Trên Windows, từ gốc project, lưu run_stage4.py vào gốc project và chạy:
.\.venv\Scripts\python.exe -m pip install pandas pyarrow
.\.venv\Scripts\python.exe .\run_stage4.py --stage3-dir .\NCKH_DISCLOSURE_VERIFICATION_STAGE3 --source .\data\research\fund_quarterly_unverified.parquet
Script tự tạo output mới có timestamp. Không ghi đè nguồn. Bỏ --csv-only để chạy kiểm tra Parquet và readback. Không chạy feature engineering PIT trên output EXPLORATORY.
Nguồn ngày công bố: https://techcombank.com/nha-dau-tu/thong-tin-tai-chinh/bao-cao-tai-chinh-vas (TCB 21/10/2025); BID công văn 9370 ngày 30/10/2025, cùng URL đã ghi trong register Stage 3.
