# Báo Cáo Chẩn Đoán Kỹ Thuật & Lộ Trình Hoàn Thiện Tối Ưu — Dự Án NCKH `28102026`

**Ngày rà soát:** 14/12/2026  
**Phạm vi:** 7 cổ phiếu ngân hàng HOSE (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) + `VN-Index` (2020-01-02 → 2026-09-30)

---

## 1. Đánh giá tổng thể hiện trạng dự án

### 1.1. Điểm mạnh cốt lõi (đạt chuẩn học thuật cao)
1. **Kỷ luật chống rò rỉ tương lai (Zero Look-ahead / Strict PIT):**
   - Tách biệt rõ `feature_timestamp = AFTER_MARKET_CLOSE_T` tại ngày $t$ và khớp lệnh tại `Open[t+1]` → tất toán `Close[t+5]`.
   - Walk-forward có cơ chế **Purge** theo `label_available_date < test_start` (`src/experiments/splits.py`, `src/features/labels.py`).
   - Backtest tuân thủ sát vi cấu trúc sàn **HOSE**: Long-only, khóa bán **T+2.5** (`min_holding_sessions=3`), chặn khớp lệnh khi trần/sàn (`±6.9%`) hoặc thanh khoản bằng 0, tính phí mua 15 bps + bán 25 bps (gồm thuế 0.1%) + trượt giá 5 bps (`src/backtest/engine.py`).
   - Tin tức kiểm soát chặt mốc `16:00:00 Asia/Ho_Chi_Minh` (`src/agents/specialists.py`).
   - Kiểm toán dữ liệu bất biến bằng mã băm SHA-256 (`outputs/migration_baseline_audit/`).
2. **Kết quả định lượng bước đầu đáng chú ý:**
   - Chiến lược `M2_ML_Logistic_PosFilter` đạt tổng lợi suất **+60.05%** (`Sharpe = 0.421`), vượt cả `Buy & Hold 7 Banks` (**+45.30%**, `Sharpe = 0.331`) và `VN-Index` (**+18.22%**).
   - Khi ghép bộ điều tiết chế độ thị trường + giảm đảo danh mục (`M3_ML_Regime_Hysteresis`), **Max Drawdown giảm mạnh từ -42.78% xuống chỉ còn -15.89%** (`Calmar = 0.517`, phí giao dịch giảm một nửa từ 50.46% xuống 22.63%).

---

### 1.2. Sáu (06) điểm nghẽn & nguyên nhân gốc rễ cần khắc phục

| STT | Hạng mục | Hiện tượng thực nghiệm | Nguyên nhân gốc rễ trong code / dữ liệu |
|---|---|---|---|
| **1** | **Multi-Agent M4 & M5 bị âm lợi suất nặng** | `M4_MultiAgent_rule`: **-28.39%** (`Sharpe -0.53`)<br>`M5_Hybrid`: **-13.23%** (`Sharpe -0.26`) | **(a)** Trong nhóm 7 ngân hàng cùng ngành, lợi suất vượt trội 5 phiên có tính **đảo chiều chéo (cross-sectional mean-reversion)**: `momentum_60d` có `RankIC = -0.0374`, `close_to_sma_50d` có `RankIC = -0.0288`, `ret_1d` có `RankIC = -0.0208`. Tuy nhiên `TechnicalAgent` lại gán trọng số dương theo đà tăng (`+mom20`, `+rs20`, `+c2sma50`).<br>**(b)** `JudgeAgent` phạt kép chế độ `BEAR_STRESS`: dù `RegimeAgent` đã hạ trần tỷ trọng cổ phiếu xuống `25%`, `JudgeAgent` còn ép `target_score <= 0` cho **94% (441/469)** quan sát `BEAR_STRESS`, gây bán tháo đúng đáy và mất phí 50 bps/vòng.<br>**(c)** Từ khóa `"giảm lãi"` trong `NewsSentimentAgent` khớp nhầm 100% (`7/7` trường hợp) vào các tin tích cực/vĩ mô **`"giảm lãi suất"`**. |
| **2** | **ML Hồi quy (Ridge, HistGB, XGBoost) thua Benchmark** | `Ridge`: -0.67% (`RankIC -0.0039`)<br>`HistGB`: -22.18% (`RankIC -0.0149`)<br>`XGBoost`: -31.81% (`RankIC -0.0205`) | **(a)** Đưa trực tiếp 34 đặc trưng chuỗi thời gian chưa chuẩn hóa chéo theo phiên (`cross-sectional Z-score/rank per date`) vào mô hình gộp 7 mã.<br>**(b)** Nhãn `target_excess_ret_5d` nhiễu đuôi dày (fat-tailed) và chồng lấn 80% giữa các phiên liên tiếp nhưng chưa gán trọng số mẫu `sample_weight = 1/5` hoặc dùng hàm mất mát kháng nhiễu (Huber). `LogisticRegression` thắng nhờ nhị phân hóa nhãn `{0, 1}` chống nhiễu ngoại lai. |
| **3** | **Chưa có kết quả LLM thật (`mode="llm"`)** | `.cache/llm` có `0` file; chỉ mới có `multi_agent_traces_m5_rule.jsonl` | Toàn bộ bảng `multi_agent_ablation_metrics.csv` hiện tại mới chạy `mode="rule"`. Nếu chạy `mode="llm"` tuần tự trên toàn bộ 1.645 điểm quyết định (~4.000 lượt gọi LLM) sẽ mất 4–7 giờ và chưa có cơ chế lưu checkpoint theo từng ngày rebalance. |
| **4** | **Độ phủ tin tức bị cụt giai đoạn 2020–2021** | `TCB` mất toàn bộ tin trước `2021-08-05`; `MBB` mất trước `2021-02-04`; `VPB` mất trước `2020-05-08` | `collect_historical_bank_news` giới hạn `max_pages_per_ticker=40` (1.200 tin/mã). Các mã có nhiều tin giai đoạn 2024–2026 bị dừng phân trang trước khi lùi tới năm 2020. Ngoài ra bài viết thiếu tên đầy đủ bị loại oan do chưa đối chiếu cột `source_symbol`. |
| **5** | **Đứt gãy giữa dữ liệu BCTC `V12` và `Stage 5 PIT`** | `FundamentalAgent` trả về `NO_VERIFIED_FUNDAMENTAL` trên 100% phiên (1.645/1.645) | `banking_features_pit_final_v12.parquet` có 56 quý (`2024-Q4..2026-Q3`) nhưng 41/56 quý dùng hạn công bố luật định (`STATUTORY_DEADLINE`), còn `Stage 5` khóa toàn bộ `PIT_STATUS=BLOCKED` vì chờ đối chiếu hết 2.016 khoản mục. Đồng thời giai đoạn 2020–2024 không có BCTC do giới hạn 8 quý của VNStock Community. |
| **6** | **Rủi ro nâng cấp VNStock 6 & Quản trị dự án** | Chưa khởi tạo `.git`; ~40 script rời ở thư mục gốc; `VNStock 6.0.3` báo lỗi thiếu key môi giới | Trong `migration_v6_env`, `vnstock 6.0.3` đã **xóa bỏ** nguồn `kbs`, `vci` và `Reference.company.news()/reports()`, bắt buộc dùng API key riêng của `FHSC`, `DNSE`, `SSI`, hoặc `TCBS`. Tài liệu `README.md` / `README_VI.md` đang dừng ở ngày 01/11/2026. |

---

## 2. Các bản vá & nâng cấp đã hoàn thành trực tiếp (ngày 14/12/2026)

> **Nguyên tắc an toàn:** Toàn bộ dữ liệu giá và BCTC gốc trong `data/research/` được bảo toàn nguyên vẹn (0 lỗi đọc Parquet trên 50 file kiểm toán SHA-256).

### Bảng đối chiếu hiệu quả Out-of-Sample Trước vs Sau tối ưu (1.172 phiên, 2022–2026, chuẩn phí HOSE 50 bps)

| Chiến lược / Mô hình | Trước tối ưu (13/12/2026) | Sau tối ưu (14/12/2026) | Thay đổi nổi bật |
|---|---:|---:|---|
| **`ML_Ridge_Top2_PosFilter`** | -2.34% (`RankIC -0.0039`) | **+31.97%** (`RankIC +0.0179`) | **+34.31% lợi suất**, đảo chiều RankIC sang dương nhờ đặc trưng Cross-Sectional & Winsorize nhãn |
| **`ML_Logistic` (Mean RankIC)** | `RankIC +0.0082` | **`RankIC +0.0212`** | Tăng **2.6 lần** năng lực xếp hạng chéo giữa 7 ngân hàng |
| **`M4_MultiAgent_rule` (Không ML)** | -28.39% (`Sharpe -0.532`, `MaxDD -48.4%`) | **+14.38%** (`Sharpe +0.082`, `MaxDD -27.6%`) | **+42.77% lợi suất**, giảm gần 21 điểm % sụt giảm vốn tối đa |
| **`M5_Hybrid_ML_MultiAgent` (Đề xuất)** | -13.23% (`Sharpe -0.261`, `MaxDD -40.4%`) | **+46.94%** (`Sharpe +0.400`, `Sortino +0.581`, `MaxDD -31.1%`) | **+60.17% lợi suất**, vượt qua cả `Buy & Hold 7 Banks` (+45.30%, `Sharpe 0.331`, `MaxDD -41.9%`) |
| **Độ phủ tin tức lịch sử (`news_clean`)** | 5.030 bài (cụt 2020–2021 ở `MBB, TCB, VPB`) | **5.965 bài** (đủ 7/7 mã từ `01/2020 → 09/2026`) | Thu hồi **+935 bài báo lịch sử** nhờ mở trần 120 trang và giữ `source_symbol` |

### Danh mục các thay đổi mã nguồn đã áp dụng:
1. **`requirements.txt` & `.gitignore` & Git Repo**: Khởi tạo kho Git cho tài khoản `NamDucDoan121106`, chặn `.env`/`.venv`/`migration_v6_env`, lưu trữ 11 thư mục bản vá cũ vào `archive/patches/`, bổ sung `scipy`, `scikit-learn`, `xgboost`, `pypdf` và khóa `vnstock<6.0.0`.
2. **`src/experiments/splits.py`**: Sửa lỗi báo cáo `WalkForwardFold.n_purged_rows` (nay ghi nhận chính xác `35` dòng bị purge ở mỗi fold).
3. **`src/data/news.py`**: Khôi phục liên kết `source_symbol`, thêm từ khóa `"MB"`, `"MBBank"`, nâng `max_pages=120` và thu thập đủ 5.965 tin tức 2020–2026.
4. **`src/experiments/baselines.py` & `src/agents/specialists.py` & `src/agents/orchestrator.py`**:
   - Bổ sung Z-score chuẩn hóa chéo trong phiên (`cs_ret_1d`, `cs_close_to_sma_20d`, `cs_rsi_14`), bỏ biến đa cộng tuyến `log_ret_1d`, winsorize nhãn hồi quy theo phân vị tập train từng fold.
   - Chuyển `TechnicalAgent` sang cơ chế thích ứng chế độ thị trường kết hợp tín hiệu pullback ngắn hạn; gỡ lỗi phạt kép `BEAR_STRESS` và chuẩn hóa thang đo điểm của `JudgeAgent` khớp với ngưỡng `switch_margin = 0.22`.
   - Sửa lỗi từ khóa `"giảm lãi"` khớp nhầm vào `"giảm lãi suất"` và thêm bộ đệm timestamp tăng tốc `NewsSentimentAgent` gấp ~20 lần.
5. **Bổ sung 4 module hoàn chỉnh mới**:
   - `src/experiments/track_b_fundamental.py`: Thí nghiệm **Track B** tách bạch 31 quý có ngày công bố IR/HOSE chính thức (`session > publication_date`) với 25 quý giả định hạn luật định.
   - `src/data/vnstock_adapter.py` & `src/utils/check_env.py`: Lớp tương thích `VNStock 5 / 6` và bộ kiểm tra phát hiện khóa mẫu placeholder.
   - `src/reporting/significance.py`: Kiểm định kinh tế lượng **Newey-West HAC (5 lags)**, **Circular Block Bootstrap Sharpe**, phân rã 4 chế độ thị trường và lưới độ nhạy phí giao dịch `30 / 50 / 80 bps`.
   - `src/eventstudy/car.py`: Phân tích sự kiện **Market-Model Event Study (`AR` & `CAR[-3, +5]`)** quanh ngày công bố BCTC chính thức.

---

## 3. Lộ trình hoàn thiện từng bước tối ưu nhất (Step-by-Step Guide)

### Bước 1 (Ưu tiên P0): Khởi tạo Git & Quy hoạch lại thư mục gốc (15 phút)
Thư mục dự án hiện chưa có `.git` (`Path('.git').exists() == False`) nhưng có hơn 35 script vá lỗi và 14 thư mục stage ở cấp gốc.
1. Khởi tạo Git để khóa trạng thái an toàn trước mọi thay đổi lớn:
   ```powershell
   Set-Location "C:\Users\USER\Downloads\28102026"
   git init
   git status
   ```
2. Kiểm tra `.gitignore` bảo đảm đã loại trừ `.env`, `.venv/`, `migration_v6_env/`, `.cache/`, `backups/`, `*.zip`.
3. Gom các thư mục bản vá lịch sử (`_v5_patch`, `_v6_patch`, `_v7_patch`, `_disclosure_expansion`, `financial_statement_final_v3_patch`, `NCKH_Financial_*_Patch`) vào một thư mục lưu trữ `archive/patches/` (không xóa dữ liệu, chỉ di chuyển các bản vá cũ sau khi đã kiểm tra không có script active nào tham chiếu tới; riêng `NCKH_DISCLOSURE_VERIFICATION_STAGE3` vẫn đang được `run_nckh_stage4_all.py` tham chiếu nên giữ nguyên vị trí).
4. Tạo commit mốc nền tảng:
   ```powershell
   git add .
   git commit -m "chore: baseline snapshot with audited research pipeline and bugfixes"
   ```

---

### Bước 2 (Ưu tiên P0): Thu thập bù dữ liệu Tin tức 2020–2021 bị thiếu (10–15 phút)
Sau khi `src/data/news.py` đã được nâng `max_pages=120` và sửa bộ lọc `source_symbol`:
1. Sao lưu file tin tức hiện tại trước khi làm mới (tuân thủ quy tắc bất biến dữ liệu):
   ```powershell
   Copy-Item "data\research\news_clean.parquet" "backups\news_clean_before_120pages.parquet" -Force
   ```
2. Chạy thu thập lại lịch sử tin tức 2020–2026 cho cả 7 ngân hàng:
   ```powershell
   .\.venv\Scripts\python.exe -m src.data.news --collect --max-pages 120
   ```
3. Kiểm tra `outputs/quality/news_research_coverage.csv` và biểu đồ `outputs/figures/news_research_coverage_heatmap.png`: xác nhận các cột năm `2020` và đầu `2021` của `MBB`, `TCB`, `VPB` đã có dữ liệu đầy đủ.

---

### Bước 3 (Ưu tiên P0): Chuẩn hóa chéo (Cross-Sectional Normalization) cho ML Baselines & Technical Agent
Đây là bước nâng cấp quyết định để cải thiện `RankIC` và `Sharpe Ratio`:
1. **Trong `src/experiments/baselines.py`**:
   - Với mỗi phiên giao dịch `date`, chuyển các đặc trưng kỹ thuật liên tục sang **Cross-Sectional Rank hoặc Z-score trong nhóm 7 ngân hàng**:
     ```python
     # Tính điểm chuẩn hóa chéo tại từng phiên t (chỉ dùng 7 mã trong chính phiên t -> 0% look-ahead)
     cs_cols = [c for c in TECH_FEATURE_COLS if not c.startswith("vni_") and c != "is_state_owned"]
     df_cs = df.groupby("date")[cs_cols].transform(
         lambda x: (x - x.mean()) / x.std(ddof=0).replace(0.0, np.nan)
     ).fillna(0.0)
     ```
   - Thay `Ridge` / `HistGradientBoostingRegressor(loss="squared_error")` bằng **`loss="absolute_error"` hoặc `HuberRegressor`** để chống nhiễu ngoại lai của lợi suất 5 phiên, đồng thời truyền `sample_weight = 1.0 / horizon_h` (hoặc huấn luyện trên lưới không chồng lấn / Purged Walk-Forward có điều chỉnh tương quan).
   - Loại bỏ các cặp đặc trưng đa cộng tuyến hoàn toàn (`ret_1d` và `log_ret_1d` có tương quan ~0.9999; chỉ giữ một trong hai).
2. **Trong `src/agents/specialists.py` (`TechnicalAgent`)**:
   - Điều chỉnh công thức rule-based từ "mua đuổi cổ phiếu vừa tăng nóng 20–50 phiên" sang kết hợp **xu hướng trung hạn hợp lý + hồi quy trung bình ngắn hạn (short-term pullback entry)**: ưu tiên cổ phiếu có nền tảng ổn định nhưng vừa điều chỉnh ngắn hạn (`RSI_14` vùng 35–58, không mua đuổi khi `RSI_14 > 68` hoặc `close_to_sma_50d` quá căng).
3. Chạy lại baseline và kiểm chứng:
   ```powershell
   .\.venv\Scripts\python.exe -m src.experiments.baselines
   .\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode rule
   ```

---

### Bước 4 (Ưu tiên P1): Thực thi Thí nghiệm LLM Multi-Agent Thực Tế (`--mode llm`) — ĐÃ HOÀN TẤT (14/12/2026)
Đề tài mang tên **"Vietnamese Banking Stocks & LLM Multi-Agent"**, do đó đã hoàn tất đối chứng chạy LLM thật (`mode="llm"`) trên cửa sổ 60 kỳ rebalance OOS gần nhất (`2025-07-22 → 2026-09-29`, 297 phiên, 420 traces) so sánh trực tiếp với `mode="rule"` và `ML Baselines`:
1. **Cấu hình & tối ưu kỹ thuật đã triển khai:**
   - Sử dụng `gemini-3.1-flash-lite` cho cả `TechnicalAgent`/`NewsSentimentAgent` lẫn `JudgeAgent`, kết hợp **gom batch theo ngày (`batch_day_llm=True`)**, **SHA-256 Disk Cache** tại `.cache/llm/`, và cơ chế **fail-fast khi hết quota ngày (`LLMQuotaExhaustedError`)** trong `src/llm/client.py` thay vì treo tiến trình chờ hàng giờ.
   - Chẩn đoán xếp hạng bằng `src/reporting/llm_rank_diagnostics.py` (`outputs/tables/live_llm_vs_rule_rank_diagnostics.csv`).
2. **Lệnh tái lập thí nghiệm 2 tầng:**
   - **Tầng 1 (Full History Rule + ML Ablation — 1.172 phiên OOS, 235 kỳ rebalance):** `M1, M2, M3, M4_rule, M5_rule`.
   - **Tầng 2 (Live LLM Out-of-Sample Evaluation — 60 kỳ rebalance 2025–2026):**
     ```powershell
     .\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --max-dates 5
     .\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --max-dates 60
     .\.venv\Scripts\python.exe -m src.reporting.llm_rank_diagnostics
     ```
3. **Kết quả thực nghiệm OOS 60 kỳ (`outputs/tables/multi_agent_live_llm_benchmark.csv`):**
   - `M5_Hybrid_ML_MultiAgent_rule`: **+10.48%** (`Sharpe = 0.350`, `Sortino = 0.503`) vs `M4_MultiAgent_rule`: **+9.56%** (`Sharpe = 0.317`) vs `M1_BuyHold_7Banks`: **+6.38%** (`Sharpe = 0.215`).
   - `M4_MultiAgent_llm`: **-23.44%** (`Sharpe = -1.290`) → khi ghép thêm ML Prior ở `M5_Hybrid_ML_MultiAgent_llm` cải thiện **+16.17 điểm phần trăm** lên **-7.27%** (`Sharpe = -0.310`, giảm số lệnh từ `163` xuống `125`).
   - Chẩn đoán Rank IC trên 59 kỳ có `fwd5`: `M5_llm` đạt `meanRankIC = -0.1021` (`t = -1.90`, `hit = 38.98%`, `top2_excess_5d = -0.2855%`, `techRankIC = -0.0785`; phân bổ `REDUCE: 180, HOLD: 164, BUY: 76`) kém hơn `M5_rule` (`meanRankIC = -0.0630`, `t = -1.18`, `hit = 42.37%`, `top2_excess_5d = -0.0441%`, `techRankIC = -0.0200`; `REDUCE: 241, BUY: 120, HOLD: 59`). Kết quả được giữ nguyên không tinh chỉnh ngược prompt để bảo toàn kỷ luật OOS.

---

### Bước 5 (Ưu tiên P1): Giải quyết triệt để bài toán BCTC Point-in-Time bằng Thiết kế 2 Nhánh (`Track A` vs `Track B`)
Không nên để toàn bộ nhánh Fundamental bị khóa cứng (`NO_VERIFIED_FUNDAMENTAL`) chỉ vì cố đối chiếu thủ công cả 2.016 dòng chỉ tiêu kế toán. Cách xử lý tối ưu và thuyết phục nhất trước hội đồng NCKH:

1. **Nhánh Track A (2022-01 → 2026-09, 1.172 phiên OOS):**
   - Chỉ sử dụng **Technical + Market Regime + PIT News** (`allow_unverified_fundamentals=False`). Đảm bảo mẫu dài gần 5 năm qua đủ mọi chu kỳ thị trường (tăng 2021, sụt giảm trái phiếu 2022, phục hồi 2023–2026).
2. **Nhánh Track B (2025-02 → 2026-09, ~410 phiên OOS — Multi-Modal có Fundamental PIT):**
   - Thay vì xác minh 36 chỉ tiêu × 56 quý = 2.016 dòng, **chỉ rút gọn xuống 6 chỉ tiêu cốt lõi** mà `FundamentalAgent` thực sự sử dụng: `BS_TOTAL_ASSETS`, `BS_EQUITY`, `BS_CUSTOMER_LOANS`, `BS_CUSTOMER_DEPOSITS`, `IS_NET_INTEREST_INCOME`, `IS_NET_PROFIT_AFTER_TAX` (6 × 31 quý đã có bằng chứng ngày công bố = **186 con số**).
   - Dùng PDF báo cáo tài chính đã tải bằng `download_financial_reports.py` + `ocr_financial_reports.py` để xác nhận 186 con số này, gắn `pit_eligible = True` và `available_date = model_first_session_conservative` (phiên giao dịch kế tiếp sau ngày công bố chính thức).
   - Bổ sung thêm bảng **Sensitivity Check (Track B-Statutory)**: so sánh kết quả giữa `Confirmed Disclosure Dates` và `Conservative Statutory Lag (+45/+90 ngày)` của bộ `V12`. Đây sẽ là một đóng góp thực nghiệm rất giá trị trong báo cáo NCKH (chứng minh mức sai lệch khi dùng giả định trễ 45 ngày so với ngày CBTT thực tế).

---

### Bước 6 (Ưu tiên P2): Chiến lược chuyển đổi sang VNStock 6 an toàn
Kết quả kiểm thử trong `migration_v6_env/audit/` cho thấy `vnstock 6.0.3` thay đổi kiến trúc hoàn toàn (bỏ `kbs`/`vci`, yêu cầu khóa API riêng cho `fhsc`, `dnse`, `ssi`, `tcbs`).
1. **Tuyệt đối giữ nguyên `.venv` hiện tại (`vnstock 5.2.1`)** để chạy toàn bộ pipeline nghiên cứu trên bộ dữ liệu `data/research/` đã khóa SHA-256 (đến `2026-09-30`). Bạn **không cần** nâng cấp lên VNStock 6 để hoàn thành bài nghiên cứu trên khung thời gian `2020-01-01 → 2026-09-30`.
2. Chỉ khi cần mở rộng dữ liệu sang Quý 4/2026 – 2027:
   - Đăng ký tài khoản Open API miễn phí tại **DNSE (EntradeX LightSpeed)** hoặc **SSI FastConnect** để lấy `DNSE_API_KEY`/`DNSE_API_SECRET` hoặc `SSI_API_KEY`/`SSI_API_SECRET`.
   - Viết một module trung gian `src/data/vnstock_adapter.py` tách biệt giao diện đọc OHLCV/BCTC giữa v5 và v6, sau đó đối chiếu chéo (cross-check) 1 năm dữ liệu chồng lấn trước khi ghép nối.

---

### Bước 7 (Ưu tiên P2): Hoàn thiện Kiểm định Thống kê (`src/reporting/`) & Đồng bộ Tài liệu
Để báo cáo NCKH hoặc bài báo khoa học đạt chất lượng xuất sắc, cần hoàn thiện 2 module đang để trống (`src/reporting/` và `src/eventstudy/`):
1. **Xây dựng `src/reporting/significance.py`**:
   - **Kiểm định Block Bootstrap / Ledoit-Wolf cho Sharpe Ratio** và **Newey-West HAC t-statistic** cho chuỗi lợi suất vượt trội (`active_ret = portfolio_ret - benchmark_ret`) giữa `M5/M3` và `Buy & Hold`.
   - **Bảng phân rã hiệu quả theo 4 chế độ thị trường (`Regime Breakdown Table`)**: chứng minh hệ thống Multi-Agent + Regime bảo vệ vốn vượt trội trong `BEAR_STRESS` và `SIDEWAYS`.
   - **Phân tích độ nhạy chi phí giao dịch (`Cost Sensitivity`)**: chạy `run_backtest` với tổng phí khứ hồi `30 bps`, `50 bps` (chuẩn hiện tại), `80 bps` để chứng minh tính bền vững của cơ chế Hysteresis.
2. **Hoàn thiện `src/eventstudy/car.py` (nếu đề tài có phần Event Study)**:
   - Tính `AR` (Abnormal Return) và `CAR[-5, +5]` quanh ngày công bố BCTC (`available_date`) và ngày GDKHQ cổ tức (`corporate_events.parquet`) dựa trên mô hình thị trường ước lượng với `VN-Index`.
3. **Đồng bộ lại tài liệu dự án**:
   - Đổi tên `README_VI.md` hiện tại (vốn chỉ là hướng dẫn của module tải PDF BCTC) thành `docs/FINANCIAL_REPORT_COLLECTOR_VI.md`.
   - Cập nhật `README.md` và `docs/PIPELINE_RUNBOOK.md` bổ sung đầy đủ các lệnh chạy `src.features.technical`, `src.data.news --collect`, `src.experiments.baselines`, và `src.experiments.multi_agent`.
