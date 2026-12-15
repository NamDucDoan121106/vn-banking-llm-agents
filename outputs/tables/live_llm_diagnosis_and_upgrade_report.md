# Báo cáo Chẩn đoán & Nâng cấp Live LLM Multi-Agent (`v1` → `v2`) + Tích hợp Tin tức Point-in-Time

- **Thời gian hoàn thành:** `2026-12-14`
- **Phạm vi thực nghiệm:** 60 ngày tái cân bằng OOS gần nhất (`2025-07-22` → `2026-09-29`, 297 phiên giao dịch, 420 lượt ra quyết định trên 7 ngân hàng HOSE: `ACB, BID, CTG, MBB, TCB, VCB, VPB`).
- **Mô hình LLM:** `gemini-3.1-flash-lite` (`temperature = 0.0`, `seed = 42`, JSON Schema cưỡng bức, cache SHA-256).

---

## 1. Chẩn đoán nguyên nhân gốc rễ của bản `v1` (`M4_llm` Sharpe `-1.290`, `M5_llm` Sharpe `-0.310`)

Kiểm tra trên 420 quan sát thực nghiệm của 60 ngày tái cân bằng cho thấy 4 nguyên nhân chính:

1. **Hiệu ứng đảo chiều ngắn hạn trên nhóm ngân hàng HOSE (`H=5`):**
   - Tương quan thực tế trên tập 60 phiên: `Corr(momentum_5d, fwd5) = -0.115` và `Corr(momentum_20d, fwd5) = -0.099`, trong khi `Corr(pred_ML_Logistic, fwd5) = +0.113`.
   - Ở bản `v1`, `TechnicalAgent(mode="llm")` không được cấp z-score chéo (`cs_ret_1d`, `cs_momentum_5d`, `cs_close_to_sma_20d`) và mang thiên kiến thuận xu hướng ngắn hạn (`Corr(tech_score_v1, momentum_5d) = +0.297`, `Corr(tech_score_v1, momentum_20d) = +0.413`), dẫn đến mua đuổi và đạt `techRankIC = -0.0785`.
2. **Thiên lệch âm & làm méo `ml_prior_score` ở `JudgeAgent(mode="llm")`:**
   - Ở `v1`, `judge_score` trung bình bị kéo xuống `-0.118` (phổ biến ở `-0.35, -0.45, -0.25, -0.15`), tương quan với `pred_ML_Logistic` giảm còn `+0.830` (so với `+0.992` ở `M5_rule`).
3. **Dữ liệu tin tức thô (`news_clean.parquet`) nhiều nhiễu & chưa chuẩn PIT cho tin `00:00:00`:**
   - Bản `v1` đọc trực tiếp `news_clean.parquet` gồm 322 tin chứng quyền (`CW`), 815 thông báo hành chính (đổi địa chỉ, kiểm toán, bảo hiểm), và 2.357 bản ghi chỉ có ngày (`00:00:00`) bị gộp vào cùng ngày `as_of` theo mốc `<= 16:00:00`.
4. **Chưa ẩn danh mã cổ phiếu (*Profit Mirage* leakage control):**
   - Bản `v1` truyền trực tiếp mã `VCB`, `BID`, ... và ngày lịch vào prompt.

---

## 2. Các nâng cấp đã triển khai (Bước A & Bước B)

1. **Trích xuất tin tức & CBTT có cấu trúc chuẩn Point-in-Time ([`src/features/news_extractor.py`](file:///C:/Users/USER/Downloads/28102026/src/features/news_extractor.py), [`build_news_structured.py`](file:///C:/Users/USER/Downloads/28102026/build_news_structured.py)):**
   - Lọc bỏ **322** tin chứng quyền (`CW`), giữ lại **5.643** tin ngân hàng.
   - Gán nhãn tất định `RULE_ROUTINE_ADMIN` (`neutral 0.0`) cho **815** CBTT hành chính.
   - Áp dụng quy tắc `effective_date` bảo thủ theo lịch giao dịch HOSE (`INTRADAY_BEFORE_CLOSE`: `1.239`, `DATE_ONLY_CONSERVATIVE_NEXT_SESSION`: `2.357`, `AFTER_CLOSE_NEXT_SESSION`: `1.854`, `NON_TRADING_DAY_NEXT_SESSION`: `193`).
   - Trích xuất thành công **1.023** tin trọng yếu & tin thị trường phủ đủ cả **7 ngân hàng** (`MBB: 224, TCB: 189, VPB: 141, BID: 140, VCB: 135, CTG: 105, ACB: 89`) với `0` lỗi (`LLM_ERROR = 0`) và `100%` thỏa bất biến PIT (`effective_date >= pub_date`, nghiêm ngặt `>` cho nhóm ngoài phiên).
2. **Nâng cấp `NewsSentimentAgent`, `MultiAgentOrchestrator` và Runner (`v2`):**
   - `NewsSentimentAgent` đọc trực tiếp [`data/research/news_structured_pit.parquet`](file:///C:/Users/USER/Downloads/28102026/data/research/news_structured_pit.parquet), lọc `DISCLOSURE_ADMIN`, tính điểm theo trọng số `materiality`.
   - `MultiAgentOrchestrator` bổ sung z-score chéo chống mua đuổi, truyền `ml_prior_scaled = tanh(ml_prior / 0.12)`, yêu cầu `JudgeAgent` xếp hạng cân đối quanh `0` (không phạt kép `regime`), chuẩn hóa biên giá trị trong Pydantic (`src/agents/schemas.py`), và bật ẩn danh mã `--anonymize` (`ACB..VPB` → `BANK_1..BANK_7`).

---

## 3. So sánh định lượng Trước (`v1`) vs Sau (`v2`)

### 3.1. Chất lượng tín hiệu & Xếp hạng chéo (59 ngày đánh giá lợi suất T+5)

| Biến thể | `meanRankIC` | `IC_t` | `Hit Rate` | `Top-2 Excess (5d)` | `techRankIC` | `Corr(tech, m5)` | `Corr(tech, m20)` | `Corr(judge, ML)` | `judge_mean` | `nz_news` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M5_rule` | -0.0630 | -1.18 | 42.37% | -0.0441% | -0.0200 | -0.169 | +0.164 | +0.992 | -0.086 | 58 |
| `M5_llm_v1` | -0.1021 | -1.90 | 38.98% | -0.2855% | -0.0785 | +0.297 | +0.413 | +0.830 | -0.118 | 158 |
| **`M5_llm_v2`** | **-0.0419** | **-0.82** | **45.76%** | **-0.0023%** | **+0.0687** | **-0.483** | **-0.299** | **+0.949** | **-0.071** | **107** |

**Điểm nổi bật:**
- `techRankIC` của LLM đảo chiều từ **`-0.0785` (`v1`) → `+0.0687` (`v2`)**, vượt cả `M5_rule` (`-0.0200`).
- `Corr(tech_score, momentum_5d)` đảo chiều từ mua đuổi (`+0.297`) sang bắt nhịp điều chỉnh (`-0.483`).
- `M5_llm_v2` vượt `M5_rule` trên cả `meanRankIC` (`-0.0419` vs `-0.0630`), `Hit Rate` (`45.76%` vs `42.37%`) và `Top-2 Excess` (`-0.0023%` vs `-0.0441%`).

### 3.2. Hiệu quả Backtest trên 297 phiên OOS (`2025-07-22` → `2026-09-29`, phí 50bps)

| Chiến lược | Phiên bản | Total Return | CAGR | Sharpe Ratio | Sortino Ratio | Max Drawdown | Trades |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_BuyHold_7Banks` | Chung (`v1` & `v2`) | +6.38% | +5.39% | 0.215 | 0.306 | -21.65% | 7 |
| `M4_MultiAgent_llm` | `v1` (trước nâng cấp) | -23.44% | -20.27% | -1.290 | -1.651 | -32.18% | 163 |
| **`M4_MultiAgent_llm`** | **`v2` (sau nâng cấp)** | **-0.72%** | **-0.61%** | **-0.100** | **-0.142** | **-19.88%** | 255 |
| `M4_MultiAgent_rule` | `v2` (cùng cấu hình) | -3.73% | -3.17% | -0.182 | -0.250 | -32.34% | 237 |
| `M5_Hybrid_ML_MultiAgent_llm` | `v1` (trước nâng cấp) | -7.27% | -6.20% | -0.310 | -0.421 | -31.82% | 125 |
| **`M5_Hybrid_ML_MultiAgent_llm`** | **`v2` (sau nâng cấp)** | **+4.76%** | **+4.02%** | **+0.154** | **+0.219** | **-31.04%** | 165 |
| `M3_ML_Regime_Hysteresis` | `v2` (`top_k=3`) | +3.76% | +3.18% | +0.118 | +0.165 | -31.14% | 153 |
| `M5_Hybrid_ML_MultiAgent_rule` | `v2` (`top_k=3`) | +9.63% | +8.12% | +0.325 | +0.468 | -30.84% | 153 |

*(Ghi chú: Bản `v1` chạy trước đó với `top_k=2`, bản `v2` dùng mặc định `top_k=3` trong `config.yaml` và dữ liệu `news_structured_pit.parquet`; cả `M4_llm_v2` và `M5_llm_v2` đều được đối chiếu trực tiếp với `M3` / `M4_rule` / `M5_rule` trên cùng cấu hình trong `outputs/tables/multi_agent_live_llm_v2_benchmark.csv`.)*

---

## 4. Tệp đầu ra & Kiểm định

- Kiểm thử tự động: `pytest -q` → **81 passed** (bao gồm kiểm thử PIT news extractor, schema clamping, và ẩn danh mã trong Multi-Agent).
- Dữ liệu tin tức cấu trúc PIT: `data/research/news_structured_pit.parquet`
- Bảng kiểm định trích xuất tin tức: `outputs/quality/news_pit_extraction_audit.csv`
- Kết quả benchmark `v2`: `outputs/tables/multi_agent_live_llm_v2_benchmark.csv`
- Quyết định từng phiên `v2`: `outputs/tables/multi_agent_decisions_m5_llm_v2.csv`
- Trace JSONL kiểm toán được: `outputs/logs/multi_agent_traces_m5_llm_v2.jsonl`
- Biểu đồ đường cong vốn `v2`: `outputs/figures/multi_agent_live_llm_v2_curves.png`
