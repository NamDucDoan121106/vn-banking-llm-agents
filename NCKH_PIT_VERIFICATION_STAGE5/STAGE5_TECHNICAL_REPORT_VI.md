# BÁO CÁO KỸ THUẬT — NCKH STAGE 5

**Phiên bản kiểm định:** 25/11/2026  
**Mục đích:** Xác minh lịch sử ngày công bố BCTC, phiên giao dịch đầu tiên có bằng chứng độc lập và tính đầy đủ của provenance trước khi dùng số liệu Fundamental trong nghiên cứu dự báo cổ phiếu ngân hàng.

## 1. Dữ liệu và phương pháp

Dataset chứa 7 ngân hàng: ACB, BID, CTG, MBB, TCB, VCB, VPB, tổng 8 quý từ Q4/2024 đến Q3/2026. Tập long-format Fundamental có 2.016 chỉ tiêu; thông tin ngày công bố được gán theo 56 tổ hợp `ticker + fiscal_period`. Stage4 đã kiểm tra 13 con số PDF từ báo cáo hợp nhất của BID/TCB Q3/2025 và giữ 94 ca đối chiếu.

Stage5 sử dụng kết quả đã có, không tự tải mới bản feed VNStock và không tái dựng metadata thiếu bằng cách ước lượng. Các bảng được nối theo khóa duy nhất `(ticker, fiscal_period, statement_type, item_code)`; số liệu PDF được kiểm tra đúng đơn vị với Python Decimal.

## 2. Bằng chứng phiên giao dịch mới

| Ngân hàng | Kỳ | Ngày công bố | Phiên kế tiếp có bằng chứng độc lập | Nguồn | Mức xác minh |
|---|---|---|---|---|---|
| TCB | 2025-Q3 | 2025-10-21 | 2025-10-22 | HOSE daily summary + own proprietary trades report | Chính thức HOSE cho phiên và ticker |
| BID | 2025-Q3 | 2025-10-30 | 2025-10-31 | HOSE daily summary + own proprietary trades report | Chính thức HOSE cho phiên và ticker |
| BID | 2026-Q3 | 2026-10-30 | 2026-11-02 | VCBS | Kế thừa Stage3, độc lập thứ cấp |
| MBB | 2026-Q3 | 2026-10-30 | 2026-11-02 | Stockbiz | Kế thừa Stage3, độc lập thứ cấp |

**Giới hạn:** chứng nhận một ngày giao dịch riêng lẻ không xác nhận tất cả lịch HOSE, giá khớp lệnh thực tế cho một mô hình, hay lúc nhà đầu tư nhìn thấy bản dữ liệu VNStock.

## 3. Bảng kết quả

| Hạng mục | Stage 4 | Stage 5 |
|---|---:|---:|
| Tổ hợp ngân hàng–quý | 56 | 56 |
| Tổ hợp có bằng chứng ngày công bố | 31 | 31 |
| Dòng có metadata ngày công bố | 1.116 | 1.116 |
| Tổ hợp có phiên độc lập đối chiếu | 2 | **4** |
| Tổ hợp có chứng từ phiên HOSE chính thức | 0 | **2** |
| Dòng thuộc quý có phiên độc lập đối chiếu | 72 | **144** |
| Trị số PDF khớp raw và có phiên HOSE | 0 | **13** |
| Ca đối chiếu cũ được lưu giữ | 94 | 94 |
| Raw values có chứng nhận provenance PIT | 0 | 0 |
| Dòng đủ điều kiện backtest PIT | 0 | 0 |

Các con số ở cột Stage4 về phiên độc lập là theo **tài liệu Stage3 được kế thừa**, không hàm ý rằng đã từng có chứng nhận chính thức HOSE cho cả hai phiên năm 2026. Có 13/2016 chỉ tiêu đạt mức figure check, 2.003 còn lại chưa có đủ chứng từ PDF. Có 25/56 quý chưa xác định được ngày công bố từ nguồn chính thức trong register. Bốn bank-quarter có phiên độc lập được xác minh; 52 tổ hợp còn lại chưa có trong sổ bằng chứng phiên Stage5.

## 4. Phân nhóm 2.016 dòng

- **13 dòng (`REVIEW_PILOT_13_NOT_BACKTEST`)**: giá trị PDF khớp raw, xác nhận được phiên HOSE, nhưng thiếu bản raw feed có mốc lịch sử và bản PDF gốc bất biến được chứng thực tại ngày công bố.
- **1.103 dòng (`EXPLORATORY_ONLY`)**: có ngày công bố nhưng chưa được đối chiếu figure mức Stage4 hoặc chưa có đủ bằng chứng.
- **900 dòng (`MISSING_RELEASE_DATE`)**: chưa có ngày công bố chính thức cho 25 quý.

Tất cả 2.016 dòng vẫn có `available_date=''`, `value_verified=False`, `pit_eligible=False`.

## 5. Kiểm định code

Bộ test **30/30 PASS** kiểm tra: invariant dòng/quý/key, kiểu cột, đơn vị, trùng số, giả cờ PIT, dữ liệu PDF bị sửa, phiên trước/ngay ngày công bố, URL giả HOSE, phân loại HOSE vs secondary, idempotent build, chữ ký SHA-256, 2 lần sinh run folder, kiểm tra Parquet output bằng **mock pandas** và guard từ chối backtest. Thực hiện build từ CSV trên môi trường này; bước ghi **Parquet thật** chưa thực thi tại đây do thiếu pyarrow. Trên Windows, `RUN_STAGE5.ps1` dùng pandas + pyarrow trong `.venv` của dự án để ghi Parquet sau khi toàn bộ validations thành công.

## 6. Quyết định nghiên cứu

**PIT_STATUS = BLOCKED.** Không thể kết luận toàn bộ dự án dự báo cổ phiếu đã sẵn sàng train/backtest với Fundamental raw. Các đầu việc còn mở: (a) tìm nguồn first-version PDF và chứng cứ bản gốc bất biến; (b) hồ sơ provider API và raw historical snapshot; (c) mở rộng kiểm tra 2.003 chỉ tiêu còn lại; (d) ngày công bố 25 quý; (e) độc lập xác minh phiên cho 52 tổ hợp còn thiếu; (f) kiểm định adjusted price/label temporal alignment và thực hiện as-of join.

## 7. Đề xuất triển khai Stage 6

Lập nhánh `document_origin` độc lập để phục dựng đúng **bản báo cáo phát hành đầu tiên** của mỗi kỳ, giữ archive + hash + thời điểm. Xây dựng kho phiên bản thông tin theo từng metric, có `effective_from` dựa trên ngày công bố và phiên độc lập; xây pipeline kiểm tra `asof_join` và walk-forward validation. Chỉ khi vượt qua mọi bước kiểm định row-level mới xây dựng `fundamental_features_PIT_APPROVED`.

Tham khảo bằng chứng và phương pháp: `SOURCE_EVIDENCE.md`, `METHODOLOGY_AND_RISK.md` và các CSV trong `outputs/`.
