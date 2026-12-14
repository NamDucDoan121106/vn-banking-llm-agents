# NCKH 28102026 — Stage 5: Xác minh Point-in-Time và bằng chứng phiên giao dịch

**Ngày kiểm tra:** 25/11/2026  
**Trạng thái:** AUDIT COMPLETED / FUNDAMENTAL **PIT BLOCKED**  
**Nguyên tắc:** Không sửa Parquet gốc. Không gán nhãn `pit_eligible=True` khi thiếu bằng chứng thời điểm bản dữ liệu thực sự khả dụng.

## 1. Phần mới so với Stage 4

- Bổ sung **2 tổ hợp quý–ngân hàng** có phiên giao dịch HOSE được xác nhận từ **văn bản chính thức HOSE**, và **giữ 2 tổ hợp** đã xác minh bằng nguồn thứ cấp độc lập ở Stage 3 (không nâng thành HOSE chính thức).
- **4/56** tổ hợp ngân hàng–quý có phiên giao dịch được kiểm chứng độc lập (2 HOSE chính thức + 2 nguồn lịch sử giao dịch thứ cấp). **144/2.016 dòng** raw thuộc các tổ hợp này; điều đó không có nghĩa là 144 giá trị đã được xác minh.
- **13/13** trị số PDF ↔ raw Stage4 trùng khớp và có phiên giao dịch HOSE chính thức ở quý thí điểm BID/TCB 2025-Q3. **0/13** xác minh được phiên bản dữ liệu VNStock có sẵn vào lịch sử để dùng backtest.
- Giữ **31/56** kỳ có ngày công bố nguồn chính thức, **1.116/2.016** dòng có metadata ngày công bố, **94** đối chiếu tài chính của Stage4.
- Tạo dataset **2.016 dòng** với trạng thái và nguyên nhân bị chặn theo **từng dòng**, **56** kỳ trong bảng kiểm toán, **13** ứng viên kiểm tra nguồn nâng cao, mẫu trống cho bằng chứng API/hash, và **hàng chờ 2.016 dòng** theo mức ưu tiên.
- **28 unit tests** gồm dữ liệu bị sửa, nhập sai ngày, giả mạo URL HOSE, trùng key, vượt ngày giao dịch và xuất Parquet mô phỏng 2 lần không ghi đè.

## 2. Tải vào thư mục dự án

Giải nén file ZIP để cấu trúc đúng như sau:

```text
C:\Users\USER\Downloads\28102026\
│  .venv\Scripts\python.exe
│  data\research\fund_quarterly_unverified.parquet   <- giữ nguyên
│  outputs\quality\
└─ NCKH_PIT_VERIFICATION_STAGE5\
   │  RUN_STAGE5.ps1
   │  build_stage5.py
   │  pit_policy.py
   │  apply_stage5_to_parquet.py
   │  guard_backtest.py
   │  test_stage5.py
   ├─ stage4_snapshot\         <- bản dữ liệu đã đóng gói, không cần chép tay Stage4
   ├─ evidence\                <- bằng chứng phiên giao dịch Stage3 + HOSE mới
   └─ outputs\                 <- các CSV kiểm toán + JSON; sẽ được tái tạo khi chạy
```

## 3. Chạy một lệnh PowerShell

Mở Terminal tại `C:\Users\USER\Downloads\28102026`:

```powershell
powershell -ExecutionPolicy Bypass -File .\NCKH_PIT_VERIFICATION_STAGE5\RUN_STAGE5.ps1
```

Lệnh sẽ xây dựng audit CSV, chạy 28 bài kiểm thử và, nếu có `pandas` + `pyarrow`, tạo bản Parquet chú giải an toàn tại:

```text
outputs\quality\fundamental_stage5\run_001\fundamental_stage5_EXPLORATORY_ONLY.parquet
outputs\quality\fundamental_stage5\run_001\execution_summary_stage5_apply.json
```

Nếu `run_001` đã có, lần chạy tiếp theo tạo `run_002`, `run_003`...; **không ghi đè**.

**Nếu muốn chạy chỉ CSV + test (không cần pandas/pyarrow):**

```powershell
powershell -ExecutionPolicy Bypass -File .\NCKH_PIT_VERIFICATION_STAGE5\RUN_STAGE5.ps1 -SkipParquet
```

**Thiếu thư viện cho Parquet:**

```powershell
.\.venv\Scripts\python.exe -m pip install pandas pyarrow
```

**Parquet gốc ở đường dẫn khác:**

```powershell
powershell -ExecutionPolicy Bypass -File .\NCKH_PIT_VERIFICATION_STAGE5\RUN_STAGE5.ps1 -ParquetPath "D:\Data\fund_quarterly_unverified.parquet"
```

### Chạy riêng từng bước

```powershell
.\.venv\Scripts\python.exe .\NCKH_PIT_VERIFICATION_STAGE5\build_stage5.py
.\.venv\Scripts\python.exe -m unittest discover -s .\NCKH_PIT_VERIFICATION_STAGE5 -p test_stage5.py -v
.\.venv\Scripts\python.exe .\NCKH_PIT_VERIFICATION_STAGE5\apply_stage5_to_parquet.py `
  --source .\data\research\fund_quarterly_unverified.parquet `
  --audit-csv .\NCKH_PIT_VERIFICATION_STAGE5\outputs\fundamental_stage5_EXPLORATORY_ONLY.csv `
  --output-root .\outputs\quality\fundamental_stage5
```

### Kiểm tra JSON sau khi chạy

```powershell
Get-Content .\NCKH_PIT_VERIFICATION_STAGE5\outputs\execution_summary_stage5.json
Get-ChildItem .\outputs\quality\fundamental_stage5 -Recurse
```

Đầu ra mong đợi: `raw_rows=2016`, `bank_quarters_with_independently_verified_session=4`, `document_figures_with_official_HOSE_verified_session=13`, `pit_eligible_rows=0`, `pit_status=BLOCKED`, `28 tests = OK`.

## 4. Các file quan trọng

| Tệp | Mục đích |
|---|---|
| `outputs/execution_summary_stage5.json` | Tổng hợp nghiên cứu và trạng thái kiểm toán |
| `outputs/fundamental_stage5_EXPLORATORY_ONLY.csv` | **2.016 dòng** với cờ thời điểm, nguồn và lý do bị chặn PIT |
| `outputs/bank_quarter_pit_evidence_register_stage5.csv` | **56** tổ hợp ngân hàng–quý với ngày công bố và phiên giao dịch đã đối chiếu |
| `outputs/pilot_13_report_origin_CANDIDATES_NOT_PIT.csv` | **13** số liệu báo cáo gốc trùng raw + phiên được xác minh, **chưa** được backtest |
| `outputs/source_lineage_manual_checklist_13_stage5.csv` | Biểu mẫu trống cho người nghiên cứu thu thập chứng cứ `raw source`, `report basis`, revision, SHA-256 |
| `outputs/fundamental_review_queue_2016_stage5.csv` | Hàng chờ: ưu tiên 13 thí điểm → 1.103 dòng có ngày → 900 dòng chưa có ngày |
| `outputs/coverage_by_bank_stage5.csv` | Tổng hợp tiến độ theo 7 ngân hàng |
| `outputs/financial_value_reconciliation_stage4_PRESERVED.csv` | **94** trường hợp đối chiếu kế thừa nguyên trạng từ Stage 4 |
| `outputs/OUTPUT_SHA256.json` | SHA-256 của đầu ra; `apply` chặn nếu audit CSV sửa sau khi build |
| `evidence/verified_exchange_session_evidence_stage5.csv` | Bằng chứng độc lập của 4 ngân hàng–quý, link HOSE / VCBS / Stockbiz |
| `SOURCE_EVIDENCE.md` | Mức độ và giới hạn của bằng chứng nguồn chính thức |
| `METHODOLOGY_AND_RISK.md` | Quy tắc thời điểm, unit, QTD/YTD, báo cáo hợp nhất/riêng lẻ, chống leakage |

## 5. Giải thích PIT — điểm dễ bị sai khi nghiên cứu

`publication_date_evidence` là **ngày báo cáo được công bố**, **không phải** ngày bản API VNStock trả đúng giá trị hiện tại. Bằng chứng phiên giao dịch chỉ cho biết cổ phiếu có giao dịch sau ngày công bố. Nó không chứng minh raw đã tồn tại trên API ở thời điểm đó hoặc không bị chỉnh hồi tố.

Bộ Stage 5 áp dụng **chính sách có độ trễ bảo thủ**: chỉ xem xét mốc sau 16:00 giờ VN của một phiên được xác minh **sau ngày công bố**. Đây là **mốc quy ước cho phân tích**, không phải dấu thời gian phát hành thực tế. Giá trị chưa đủ bằng chứng vẫn phải để trống `available_date`, và tuyệt đối không dùng làm đầu vào cho huấn luyện PIT.

Hai luồng cần phân biệt:

1. **VNStock raw**: cần bản snapshot có ngày/giờ đã được lưu **tại thời điểm lịch sử**, report basis, số phiên bản và revision. Tải lại ngày hôm nay không chứng minh bản năm 2025 giống hệt.
2. **Document-origin reconstructed**: có thể tái dựng dữ liệu bằng bản báo cáo gốc được chứng minh tồn tại khi phát hành, ghi nhận hash/phiên bản, đơn vị, kỳ QTD/snapshot, và ngày/phiên giao dịch; phải kiểm định độc lập trước khi tạo dataset PIT mới. File Stage 5 mới là **pilot candidate** chứ chưa đủ duyệt.

## 6. Điều KHÔNG được làm

- Không đổi tay `pit_eligible=False` thành `True` để chạy backtest.
- Không điền `available_date` bằng `model_first_session_conservative` chưa được xác minh từ Stage 3.
- Không thay `report_basis` trống của VNStock bằng `CONSOLIDATED` chỉ vì 13 số liệu giống báo cáo hợp nhất.
- Không dùng hàng năm đã kiểm toán để suy ra ngày phát hành BCTC quý lần đầu.
- Không trộn thu nhập 9 tháng (YTD) với lợi nhuận quý III riêng (QTD).
- Không dùng Close/indicator ngày t để dự báo hoặc khớp lệnh ở **mở cửa ngày t**.
- Không dùng biến tính từ dữ liệu giá chưa xác nhận corporate-action adjustment để tuyên bố performance đầu tư đã được kiểm toán.

## 7. Bước tiếp theo (Stage 6)

Sau khi xác minh và lưu lại provenance của từng giá trị nguồn, tạo riêng **Fundamental PIT candidate versioned store**, reviewer sign-off, market-close as-of join, kiểm tra no-lookahead theo từng ngày, rồi mới làm training/backtest. Trong lúc chờ, có thể thí nghiệm dự báo chỉ bằng dữ liệu giá đã được kiểm toán; đánh dấu rõ `EXPLORATORY_ONLY` nếu còn điểm thiếu nguồn giá.

**Cần nhớ:** Các file Stage5 được thiết kế để tránh mất dữ liệu và tránh false-positive nghiên cứu. Trạng thái `BLOCKED` là một kết quả kiểm toán có ý nghĩa.
