# Module tự động tìm và tải báo cáo tài chính ngân hàng

Module này hoạt động độc lập với `src/data/fundamentals.py` hiện tại, vì vậy không làm thay đổi các file Parquet, dữ liệu VNStock/VCI, dữ liệu giá hoặc bảng disclosure đã có.

## 1. Cấu trúc module

| Đường dẫn | Chức năng |
|---|---|
| `src/data/financial_report_collector.py` | Quét trang IR chính thức, tìm PDF theo kỳ, kiểm tra PDF, tải xuống và tính SHA-256 |
| `config/financial_report_sources.yaml` | Cấu hình nguồn IR và domain được phép tải của 7 ngân hàng |
| `download_financial_reports.py` | Lệnh chạy từ thư mục gốc project |
| `tests/test_financial_report_collector.py` | Unit tests cho nhận diện kỳ, loại báo cáo, ngày công bố, link và tải PDF |

## 2. Chạy thử trước (dry-run) và tải thật

```powershell
# Chạy thử không tải PDF
.\.venv\Scripts\python.exe download_financial_reports.py --period 2025Q3 --tickers ACB BID CTG MBB TCB VPB VCB --basis both --dry-run

# Nếu trang IR render bằng JavaScript, bật Selenium Chrome
.\.venv\Scripts\python.exe download_financial_reports.py --period 2025Q3 --tickers ACB BID CTG MBB TCB VPB VCB --basis both --dry-run --render-js

# Chạy tải PDF chính thức
.\.venv\Scripts\python.exe download_financial_reports.py --period 2025Q3 --tickers ACB BID CTG MBB TCB VPB VCB --basis both
```

## 3. Đầu ra và nguyên tắc kiểm toán

- File PDF lưu tại `data/research/financial_reports/<TICKER>/<PERIOD>/*.pdf` kèm mã băm SHA-256.
- Nhật ký và độ phủ lưu tại `outputs/quality/financial_report_*.csv`.
- Không tự động ghi đè `data/research/fundamental_raw` hay gán `pit_eligible=True` nếu chưa qua bước đối chiếu số liệu và ngày công bố chính thức.
