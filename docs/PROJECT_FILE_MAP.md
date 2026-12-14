# Project file map — NCKH 28102026

Tài liệu này giải thích vai trò của các file đang có trong bản dự án được kiểm tra ngày 01/11/2026. Không xóa dữ liệu gốc hoặc file chưa được đối chiếu chỉ vì tên có vẻ trùng.

## 1. Các script ở thư mục gốc

| File | Vai trò | Quyết định |
|---|---|---|
| `download_bank_data.py` | Tải OHLCV 7 ngân hàng, lưu shard/cache và `ohlcv_long.parquet` | Giữ; chỉ chạy khi muốn làm mới dữ liệu giá |
| `check_ohlcv_quality.py` | Kiểm định dữ liệu giá ngân hàng | Giữ; chạy sau khi thu thập/làm mới giá |
| `clean_vnindex.py` | Tạo VN-Index sạch từ KBS, dùng báo cáo đối chiếu VCI và ghi nhật ký thay thế | Giữ; pipeline nghiên cứu đang dùng file này |
| `merge_market_data.py` | Ghép OHLCV ngân hàng với VN-Index theo ngày | Giữ; tạo `market_merged.parquet` |
| `build_fundamental_dataset.py` | Đọc 21 file raw Fundamental và chuẩn hóa thành long format | Giữ; chạy khi thay đổi/tải lại dữ liệu raw |
| `build_fundamental_features.py` | Tạo các đặc trưng Fundamental khám phá | Giữ; chưa dùng cho backtest PIT |
| `validate_balance_features.py` | Kiểm tra phương trình kế toán và tỷ trọng tài sản | Giữ; là bước quality audit |
| `build_banking_ratios.py` | Tạo ROE/ROA annualized provisional | Giữ tạm; chỉ exploratory vì cơ sở kỳ lợi nhuận chưa xác minh |
| `download_vnindex.py` | Script tải VN-Index phiên bản trước, đầu ra/validation không đồng nhất với luồng clean mới | Lưu trữ; không dùng trong pipeline chính hiện tại |
| `inspect_data.py` | In thông tin các Parquet trong `data/processed/` cũ | Lưu trữ nếu không còn dùng; chỉ là tiện ích xem dữ liệu |

## 2. Module trong `src/`

| Module | Vai trò | Quyết định |
|---|---|---|
| `src/data/prices.py` | API thu thập, cache và kiểm tra OHLCV của kiến trúc cũ | Giữ, nhưng không dùng để ghi đè dữ liệu research trước khi refactor đường dẫn và schema |
| `src/data/fundamentals.py` | API thu thập và chuẩn hóa BCTC theo logic cũ | Giữ, cần refactor cho schema VNStock 5 `period/id/name/value`, cache và PIT |
| `src/data/events.py` | Chuẩn hóa sự kiện doanh nghiệp | Giữ |
| `src/data/news.py` | Thu thập/làm sạch tin tức; hiện có luồng sample | Giữ, nhưng tách dữ liệu mẫu khỏi dữ liệu thật |
| `src/data/disclosures.py` | Thu thập/lưu công bố thông tin | Giữ, cần hoàn thiện nguồn và timestamp |
| `src/llm/client.py` | Client gọi LLM | Giữ |
| `src/features/` | Nơi xây dựng Technical/Fundamental Features | Giữ; patch cung cấp `technical.py` |
| `src/agents/`, `src/backtest/`, `src/experiments/`, `src/regime/`, `src/eventstudy/`, `src/reporting/` | Khung kiến trúc cho các giai đoạn sau | Giữ; hiện phần lớn là placeholder, chưa phải tính năng hoàn chỉnh |
| `src/utils/` | Config, paths, logging, seed, kiểm tra PIT | Giữ |

## 3. Data: single source of truth hiện tại

### Nguồn nghiên cứu được chọn

- `data/research/ohlcv_long.parquet`: OHLCV 7 ngân hàng, dữ liệu nguồn nghiên cứu hiện tại.
- `data/research/vnindex_kbs_raw.parquet`: VN-Index KBS gốc.
- `data/research/vnindex_clean.parquet`: VN-Index đã được đối chiếu và làm sạch.
- `data/research/market_merged.parquet`: dữ liệu OHLCV ngân hàng đã ghép với VN-Index.
- `data/research/fundamental_raw/`: 21 báo cáo raw từ VNStock, 7 mã × 3 loại báo cáo.
- `data/research/fund_quarterly_unverified.parquet`: Fundamental chuẩn hóa 2.016 giá trị, ngày công bố chưa xác minh.
- `data/research/fundamental_features_exploratory.parquet`: đặc trưng Fundamental khám phá.
- `data/research/banking_ratios_provisional.parquet`: ROE/ROA provisional; không dùng cho backtest chính thức.
- `data/research/balance_features_exploratory.parquet`: đặc trưng bảng cân đối khám phá.

### Dữ liệu cần giữ để truy vết

- `data/raw/`: cache OHLCV theo mã và năm; giữ để có thể tái lập tải dữ liệu khi cache còn hợp lệ.
- `outputs/quality/`: CSV/JSON audit, source review và cleaning log; giữ làm bằng chứng quy trình.
- `scripts/archive/`: các script đã dùng cho kiểm tra từng bước; giữ để truy vết nhưng không chạy trong pipeline chính thường xuyên.

### Dữ liệu legacy / chưa dùng làm nguồn chính

- `data/processed/*.parquet`: dữ liệu từ pipeline gốc; giữ tạm cho đến khi đối chiếu schema/nguồn/row count. Không dùng thay cho `data/research/` trong nghiên cứu hiện tại.
- `data/research/vnindex.parquet`: có thể là bản 1.000 dòng cũ; không dùng nếu chưa xác minh bằng số dòng và khoảng ngày.
- `data/research/{TICKER}.parquet` và `VCB_*_raw.parquet`: có khả năng trùng với shard hoặc bộ raw mới. Giữ cho đến khi so sánh hash/schema/giá trị.
- `data/research/fundamentals_pilot_VCB.parquet`: pilot, có thể lưu trữ sau khi không còn phụ thuộc; không phải bộ 7 ngân hàng chính.

## 4. Những gì không được xem là đã hoàn thành

- `Adj Close` chưa được xác minh theo sự kiện cổ tức/quyền; technical features từ `Close` chỉ có trạng thái exploratory.
- Fundamental hiện chỉ có 8 quý, từ `2024-Q4` đến `2026-Q3`, do giới hạn tài khoản VNStock Community.
- Ngày công bố BCTC chưa được xác minh; `available_date` không được coi là hợp lệ cho PIT/backtest.
- CIR, NIM chuẩn, NPL, Deposit Growth chưa đủ khoản mục đầu vào.
- News sample không thay thế dữ liệu tin tức thực có timestamp.
- Chưa có kết quả ML Baseline/Multi-Agent/backtest được xác nhận.

## 5. Quy tắc xóa file

1. Không xóa bất kỳ Parquet/CSV nào trong `data/research/` hoặc `outputs/quality/` trước khi có bản sao và đối chiếu.
2. Script thăm dò một lần có thể nằm trong `scripts/archive/`; archive không đồng nghĩa xóa.
3. Chỉ xóa dữ liệu trùng sau khi xác minh cùng schema, cùng khoảng ngày, cùng số dòng và nội dung tương ứng.
4. Không đưa `.env`, `.venv`, cache Python hoặc dữ liệu cá nhân vào ZIP chia sẻ.
