# NCKH — Hệ Thống Đa Tác Tử LLM & Học Máy Hỗ Trợ Ra Quyết Định Giao Dịch Cổ Phiếu Ngân Hàng Việt Nam (HOSE)

**Tác giả / GitHub:** [NamDucDoan121106](https://github.com/NamDucDoan121106) | **Repository:** [vn-banking-llm-agents](https://github.com/NamDucDoan121106/vn-banking-llm-agents)  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NamDucDoan121106/vn-banking-llm-agents/blob/main/notebooks/01_live_llm_colab_t4.ipynb)  
**Đề tài chuẩn BM02:** *Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán.*  
**Danh mục nghiên cứu:** 7 ngân hàng niêm yết sàn HOSE (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) + chỉ số tham chiếu `VN-Index`  
**Tập dữ liệu nghiên cứu đóng băng (BM02):** `2020-01-02` → `2026-09-30` (1.681 phiên, 11.762 quan sát OHLCV, 5.643 tin tức PIT sau lọc CW, 56 quý BCTC chuẩn hóa V12 / 31 quý xác minh ngày công bố IR).  
**Phân vùng Real-Time tách biệt (`data/live/`, `outputs/live_bot/`):** Bot tự động thu thập đa nguồn mỗi 30 phút (CafeF OHLCV/CBTT/RSS, Vietstock RSS, VnExpress RSS, BCTC 27 quý `2020-Q1 → 2026-Q3` với `189/189` kỳ PIT & `160` sự kiện cổ tức/tăng vốn) mà **không làm thay đổi** dữ liệu nghiên cứu gốc.

---

## 1. Tổng Quan Những Gì Đã Xây Dựng & Kiến Trúc Hệ Thống

Hệ thống kết hợp **Cross-Sectional ML Prior** với **Hội đồng Đa Tác Tử chuyên biệt** (`TechnicalAgent`, `FundamentalAgent`, `NewsSentimentAgent`, `RegimeAgent`, `PortfolioJudgeAgent`), mở rộng thêm **Bot Tự học Nhân quả (`M6`)**, **Kiến trúc Tranh biện Đa vòng Bull/Bear + Phủ quyết Rủi ro (`M7`)**, bộ khớp lệnh vi cấu trúc sàn **HOSE**, và **Web App Tư vấn Đầu tư AI thời gian thực**:

1. **Đồng bộ thời gian nghiêm ngặt (`AFTER_MARKET_CLOSE_T`)**: Mọi tín hiệu cuối phiên $t$ (tin tức lọc `published_at <= 16:00:00+07:00`, BCTC khả dụng chặt từ `session > publication_date`) chỉ được khớp lệnh tại giá mở cửa phiên kế tiếp `Open[t+1]`.
2. **Purged Walk-Forward Validation**: 10 folds mở rộng (`2022-01-13` → `2026-09-30`, 1.172 phiên Out-of-Sample), tự động purge `horizon = 5` phiên giữa Train và Test (`assert_labels_no_overlap`). Phân tách chuẩn BM02: `Train (2020–2024)` / `Val (2025)` / `Test (01–09/2026)`.
3. **Mô phỏng Sổ lệnh & Vi cấu trúc sàn HOSE (`src/exchange/`)**:
   - Long-only, thanh toán **T+2.5** (`min_holding_sessions = 3`), lô chẵn 100 cổ phiếu, bước giá HOSE (`10 / 50 / 100 VND`), biên độ `±7%` khóa trần/sàn.
   - Cơ sở `50 bps` khứ hồi (mua `15 bps` + bán `25 bps` gồm thuế `0.10%` + trượt giá `5 bps`/chiều) và kiểm định tải trọng trên **Limit Order Book (LOB)** từ `1 tỷ → 50 tỷ VND`.
4. **Bot Tự học Nhân quả & Tối ưu Token (`M6` — `src/agents/self_learning_bot.py`)**:
   - `OnlineRegimeHedgeLearner` (`0 token`): Cập nhật trọng số tác tử theo từng chế độ thị trường chỉ khi lệnh trước đã tất toán (`settle_date <= as_of`).
   - `SelfLearningHOSEBot`: Ẩn danh hóa `BANK_1..BANK_7` (`0` ca rò rỉ tên mã thật), nén prompt dạng bảng chuẩn hóa giúp giảm **91.81% token** (`961.9` tokens/phiên tái cân bằng).
5. **Kiến trúc Tranh biện Đa vòng & Tác tử Phủ quyết Rủi ro (`M7` — `src/agents/debate_veto.py`)**:
   - `BullAgent` (Phe Mua) vs `BearAgent` (Phe Bán/Phản biện Rủi ro) tranh biện 1–2 vòng phản biện chéo trước khi `DebateJudgeAgent` ra phán quyết sơ bộ.
   - `RiskComplianceVetoAgent` kiểm duyệt độc lập sau Judge theo 6 quy tắc an toàn HOSE/BM02 (chặn mua trong `BEAR_STRESS` yếu, mua đuổi quá mua `RSI >= 72 & z5 >= 1.1`, tin tiêu cực mạnh, biến động cực cao, tranh biện giằng co cao, thiếu BCTC PIT khi thị trường biến động) kết hợp tùy chọn `LLM Risk Officer` (không thể vô hiệu hóa `HARD_VETO`).
6. **Thu thập Đa nguồn Tự động & Web App Tư vấn Đầu tư AI (`src/live/`, `src/web/`)**:
   - Bộ thu thập tự chạy nền định kỳ (mặc định 30 phút/lần) tổng hợp giá OHLCV, tin tức đa nguồn (`CafeF CBTT/RSS`, `Vietstock RSS`, `VnExpress RSS`, gắn nhãn cảm xúc tiếng Việt 0-token), lịch sử BCTC 27 quý (`2020-Q1 → 2026-Q3`) và lịch sử cổ tức/tăng vốn (`160` sự kiện).
   - Giao diện Web App 100% tiếng Việt: thanh tỷ trọng phân bổ theo vốn & khẩu vị rủi ro (`P0 Vol-Target Guard`), biểu đồ tương tác `30P/60P/90P/180P`, phân rã 5 tác tử, **khung Tranh biện Bull vs Bear & Kiểm duyệt Veto trực tiếp**, tab BCTC 2020–2026 & Sự kiện quyền, cùng **Chatbot AI thu gọn góc màn hình** (Gemini LLM + tự động fallback 0-token).
7. **Tối ưu gọn nhẹ & Kiểm thử tự động (`127/127` unit tests)**:
   - Giao tiếp Gemini/OpenAI/Anthropic/Ollama trực tiếp qua REST `requests` (không cần cài các SDK nặng trong `requirements.txt`), kèm SHA-256 Disk Cache và cơ chế dừng sớm khi hết quota (`LLMQuotaExhaustedError`).

---

## 2. Tổng hợp Kết quả Thực nghiệm Đã kiểm chứng

> Báo cáo tự động đồng bộ hoàn toàn từ CSV/Parquet: [`outputs/tables/BM02_FINAL_RESEARCH_SUMMARY.md`](outputs/tables/BM02_FINAL_RESEARCH_SUMMARY.md)

### 2.1. Track A — ML Baselines (Walk-Forward 10 folds, 1.172 phiên OOS)
| Mô hình | Hit-Rate | Mean RankIC | Lợi suất (PosFilter) | Sharpe | MaxDD | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| **M1: Buy & Hold 7 Banks** | — | — | +45.30% | +0.331 | -41.90% | Thụ động |
| **ML_Ridge** | 48.60% | +0.0179 | **+31.97%** | **+0.244** | -45.56% | Tốt nhất về lợi nhuận ròng Track A |
| **ML_Logistic** | 51.83% | +0.0212 | +8.03% | +0.064 | -42.46% | ML Prior mặc định (F1 3 lớp: 0.3218) |
| **ML_MLP `(32,16)`** | **53.91%** | **+0.0389** | +14.43% | +0.125 | **-35.08%** | Hit-rate cao nhất (*Accuracy ≠ Net Profit*) |
| **ML_HistGB** | 53.24% | -0.0161 | -36.62% | -0.566 | -48.35% | Quá khớp bảng cắt ngang nhỏ |
| **ML_XGBoost** | 47.07% | -0.0214 | -18.16% | -0.166 | -44.48% | Không ổn định theo fold |

### 2.2. Nghiên cứu Cắt lớp Đa tác tử (`M1..M5`, `top_k = 3`, `50 bps`)
| Chiến lược (1.172 phiên OOS) | Tổng lợi suất | CAGR | Sharpe | Sortino | MaxDD | Vượt trội vs VNI | Số lệnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: Buy & Hold 7 Banks** | +45.30% | +8.37% | +0.331 | +0.455 | -41.90% | +27.08% | 7 |
| **M2: ML Logistic (PosFilter)** | +14.60% | +2.97% | +0.114 | +0.160 | -43.07% | -3.62% | 576 |
| **M3: ML + Regime + Hysteresis** | +29.87% | +5.78% | +0.245 | +0.349 | -31.14% | +11.65% | 521 |
| **M4: Multi-Agent (Rule, No ML)** | -3.14% | -0.68% | -0.140 | -0.191 | -32.34% | -21.35% | 928 |
| **M5: Hybrid ML + Multi-Agent (Đề xuất)** | **+50.19%** | **+9.14%** | **+0.440** | **+0.638** | **-30.84%** | **+31.97%** | **540** |

- **Leave-One-Agent-Out Ablation (`outputs/tables/agent_component_ablation.csv`):** Bỏ `MLPrior` giảm Sharpe mạnh nhất (`-0.580`), bỏ `TechnicalAgent` giảm `-0.244`, bỏ `Hysteresis` giảm `-0.141`, bỏ `RegimeExposureCap` làm MaxDD sụt thêm **-14.01 điểm %** (`-30.84% → -44.85%`).
- **Bảo vệ pha suy giảm (`BEAR_STRESS`, 339 phiên):** `M5` chỉ giữ tỷ trọng cổ phiếu trung bình `22.5%`, đạt lợi suất chủ động năm hóa **+37.51%** so với VN-Index.
- **Tập kiểm tra BM02 `Test_2026` (01–09/2026, 182 phiên):** Khi `M1 Buy & Hold` giảm `-1.50%`, `M5_rule` là chiến lược duy nhất giữ dương (**+0.01%**, `+1.12%` vs VNI, MaxDD `-13.92%`, Accuracy 3 lớp **43.25%**, Macro-F1 **0.3637**).

### 2.3. Tiến hóa Live LLM, Tự học Nhân quả (`M6`) & Tối ưu Token (60 kỳ tái cân bằng, `2025-07-22 → 2026-09-29`)
| Biến thể (`top_k = 3`, 297 phiên) | API Calls | Tổng Tokens | Tiết kiệm Token | Chi phí (VND) | Rò rỉ mã | Mean RankIC | Tổng lợi suất | Sharpe | MaxDD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1: Buy & Hold 7 Banks** | 0 | 0 | — | 0 | 0 | — | +6.38% | +0.215 | -21.65% |
| **M5: Rule Baseline** | 0 | 0 | +100.00% | 0 | 0 | -0.0593 | +9.63% | +0.325 | -30.84% |
| **M5_llm_v1** (Pre-upgrade) | 180 | 601,762 | +14.65% | 2,833 | 44 | -0.1021 | -14.24% | -0.627 | -35.86% |
| **M5_llm_v2** (Anonymized + StructNews) | 180 | 591,817 | +16.06% | 2,732 | **0** | -0.0419 | +4.76% | +0.154 | -31.04% |
| **M5_llm_v2_pit31** (5 Agent + BCTC 31Q) | 211 | 705,089 | 0.00% | 3,318 | **0** | -0.0344 | **+9.84%** | **+0.333** | **-27.85%** |
| **M5_SelfLearning_OnlineHedge_0Tok** | **0** | **0** | **+100.00%** | **0** | **0** | -0.0369 | **+18.90%** | **+0.641** | **-24.05%** |
| **M6_SelfLearning_LLM_Compact** | **66** | **57,714** | **+91.81%** | **287** | **0** | **-0.0146** | +4.35% | +0.141 | -28.69% |

### 2.3b. Đối chiếu Kiến trúc: Hội đồng 1 Vòng (`M5`/`M6`) vs Tranh biện Đa vòng + Tác tử Phủ quyết Rủi ro (`M7 Debate & Risk Veto`)
Nguồn: [`outputs/tables/debate_veto_full_oos_ablation.csv`](outputs/tables/debate_veto_full_oos_ablation.csv), [`outputs/tables/debate_veto_architecture_benchmark.csv`](outputs/tables/debate_veto_architecture_benchmark.csv), [`outputs/figures/debate_veto_comparison.png`](outputs/figures/debate_veto_comparison.png)
- **Toàn kỳ OOS 1.172 phiên (0 token, đồng chuẩn BCTC PIT 31Q):** `M5_SinglePass_rule` đạt `+43.49%` (Sharpe `+0.377`, MaxDD `-31.34%`); chuyển sang `M7_Debate_R1_Veto_rule` nâng `mean_rank_ic` lên **`+0.0148`** và giảm MaxDD xuống mức thấp nhất **`-29.19%`** nhờ tỷ lệ phủ quyết **`6.50%`**, nhưng tổng lợi suất giảm còn `+10.15%` do bộ lọc rủi ro bảo thủ loại bớt các lệnh bắt nhịp hồi.
- **Cửa sổ Live LLM 60 kỳ (`gemini-3.1-flash-lite`, `0` rò rỉ mã cổ phiếu thật):**
  - `M7_Debate_R1_Veto_LLM` (3 calls/kỳ = `180` calls, `182,729` tokens, `3,045.5` tok/kỳ, `970 VND`, veto `13.81%`): hạ MaxDD từ `-36.75%` (No-Veto) xuống `-32.46%` (lợi suất `-12.24%`).
  - `M7_Debate_R2_Veto_LLM` (2 vòng phản biện + LLM Risk Officer = `360` calls, `366,189` tokens, `6,103.1` tok/kỳ, `1,947 VND`, veto `57.14%`): đạt mức kiểm soát sụt giảm sâu tốt nhất nhóm LLM (**MaxDD `-27.20%`** vs `-27.85%` của `M5_llm_v2_pit31`, `mean_rank_ic` cải thiện từ `-0.0856` lên `-0.0567`), nhưng tiêu tốn gấp **6.3x token** so với Single-Pass Compact `M6` (`961.9` tok/kỳ) và bị pha loãng lợi suất (`-10.15%`) khi phủ quyết quá dày.

### 2.4. Tài khoản Giả lập 500 Triệu VND & Sổ lệnh Thực tế HOSE
Nguồn: [`outputs/paper_trading/account_comparison_500m_vnd.csv`](outputs/paper_trading/account_comparison_500m_vnd.csv) & [`outputs/tables/hose_lob_execution_stress_test.csv`](outputs/tables/hose_lob_execution_stress_test.csv)
- **Tài khoản 500M VND qua Sổ lệnh HOSE (Lô 100, T+2.5, 60 kỳ):**
  - `Acc3_Trained_5Agent_LLM_v2_pit31`: **537,348,230 VND (`+7.47%`, Sharpe `+0.251`, vượt `+112.9M VND` so với Bot Random chưa train `424.5M VND`, vượt `+118.2M VND` so với `LLM_v1` `419.1M VND`)**.
  - `Acc4_SelfLearning_Bot_M6`: **510,784,288 VND (`+2.16%`, Win Rate đóng lệnh cao nhất `45.10%`, vượt `+86.3M VND` so với Bot Random)**.
- **Kiểm định Sức chịu tải Vốn (HOSE LOB `1 tỷ → 50 tỷ VND`):** `M5_llm_v2_pit31` duy trì tỷ lệ khớp `90.01%` và vẫn giữ lãi `+2.55%` ở quy mô `50 tỷ VND`, trong khi `M5_rule` suy giảm thành `-7.80%` từ mức `20 tỷ VND` do tập trung danh mục cao.
- **Event Study (`outputs/tables/event_study_structured_news_summary.csv`):** Nhóm tin trọng yếu `market_commentary` (`n=49`) có CAR `[-3,+5] = +2.12%` (`t = +2.937, p = 0.0051`), tin `earnings` (`n=16`) có dấu hiệu *sell-the-news* (`CAR[0,+5] = -1.87%`, `p = 0.0859`).

---

## 3. Tự Đánh Giá Trung Thực Mô Hình (BM02 Readiness & Hạn chế)

### Điểm mạnh đã đạt được
1. **Đúng 100% tinh thần tên đề tài BM02:** Đã triển khai đầy đủ kiến trúc 5 tác tử + ML Prior + PIT BCTC + PIT Tin tức + Sổ lệnh HOSE + Bot tự học nhân quả + Bot thời gian thực, không gian lận p-hacking.
2. **Bảo chứng PIT & An toàn chống rò rỉ:** 0 rò rỉ dữ liệu giá/BCTC/tin tức/nhãn; 0/420 rò rỉ tên mã thật khi bật `anonymize=True`; 127/127 unit tests vượt qua.
3. **Chi phí cực thấp & khả năng chịu tải thật:** `M6` chỉ tốn ~`287 VND` cho 60 chu kỳ lịch sử (`~4.6 VND/ngày` ở chế độ live); `OnlineHedge` chạy hoàn toàn 0 token nhưng cho Sharpe `+0.641` trên cửa sổ 60 kỳ và `+34.55%` trên toàn kỳ OOS.

### Hạn chế thực nghiệm cần nêu thẳng khi bảo vệ NCKH
1. **Chênh lệch Sharpe toàn kỳ chưa có ý nghĩa thống kê ở mức 5%:** `M5_rule` vs `VN-Index` trên 1.172 phiên có `Delta Sharpe = +0.311` (`boot p = 0.2473`, `NW p = 0.6073`) do mẫu 5 năm ngắn và 7 cổ phiếu ngân hàng có tương quan nội ngành rất cao.
2. **LLM thuần (không có ML Prior) chưa thể tự đứng độc lập:** `M4_MultiAgent_llm` thua lỗ (`-0.72%` đến `-6.22%`). LLM hiện đóng vai trò tốt nhất là **lớp tổng hợp đa phương thức, giải trình quyết định và điều chỉnh thứ bậc quanh ML Prior**, không phải bộ dự báo thay thế hoàn toàn mô hình định lượng.
3. **Dữ liệu BCTC chỉ phủ 8 quý (`2024-Q4..2026-Q3`):** Chỉ 31/56 quý có ngày công bố IR sơ cấp; chưa đủ chuỗi lịch sử 2020–2024 để huấn luyện ML cơ bản dài hạn.
4. **Sụt giảm nhẹ trên `Test_2026` & chi phí quay vòng của `M6`:** Trên `Test_2026` (ngành ngân hàng đi ngang `-1.50%`), `M5_rule` giữ được `+0.01%` nhưng `M6_LLM_Compact` giảm `-3.08%` và phát sinh `205` giao dịch (chi phí phí/thuế kéo lợi nhuận ròng trên tài khoản 500M VND từ tiềm năng gộp xuống `+2.16%`).
5. **Chỉ phục vụ tham khảo học thuật:** Mọi bot giấy và bot thời gian thực (`realtime_bot.py`) chỉ ghi nhận giả lập/khuyến nghị tham khảo, **không nối trực tiếp vào API đặt lệnh tiền thật**.

---

## 4. Hướng Dẫn Chạy Chi Tiết & An Toàn Nhất (Windows PowerShell)

### 4.1. Năm Quy tắc An toàn Bắt buộc
1. **Bảo mật khóa API:** Sao chép `.env.example` thành `.env`, chỉ điền khóa cá nhân tại máy cục bộ. **Tuyệt đối không** `git add -f .env` hoặc chia sẻ log trong `.cache/llm/` lên repository công khai.
2. **Không ghi đè dữ liệu gốc:** Thư mục `data/research/` là bản đóng băng cho bài báo/đề tài BM02. Mọi đồng bộ trực tuyến mới phải đi qua `src.live` vào `data/live/`.
3. **Chạy 0-token trước, Live LLM sau:** Luôn kiểm thử luồng dữ liệu với `--mode rule` hoặc `--offline-hedge` (0 VND) trước khi gọi API LLM.
4. **Hạn mức API an toàn:** Các lệnh `--mode llm` đã có sẵn **SHA-256 Disk Cache** và cơ chế dừng an toàn khi chạm giới hạn quota (`LLMQuotaExhaustedError`), tự động fallback về `OnlineHedge (0 token)` ở bot thời gian thực.
5. **Luôn dùng Python trong `.venv`:** Thực thi bằng `.\.venv\Scripts\python.exe` để tránh xung đột thư viện hệ thống.

### 4.2. Bước 0 — Cài đặt Môi trường (Chỉ chạy 1 lần khi clone mới)
```powershell
git clone https://github.com/NamDucDoan121106/vn-banking-llm-agents.git
cd vn-banking-llm-agents
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Mở .env và điền GEMINI_API_KEY (tùy chọn; có thể chạy 100% chế độ 0-token không cần API key)
```

### 4.3. Bước 1 — Kiểm tra Môi trường & 127 Unit Tests (Bắt buộc trước mọi bước)
```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.utils.check_env
.\.venv\Scripts\python.exe -m pytest -q
```
> Kết quả mong đợi: `No broken requirements found.` và `127 passed`.

### 4.4. Bước 2 — Tái lập Toàn bộ Nghiên cứu Offline (0 Token / 0 VND)
Chạy tuần tự từng module từ nền tảng đến báo cáo tổng hợp:
```powershell
# 1. Track A: Walk-Forward ML Baselines (Ridge, Logistic, HistGB, XGBoost, MLP)
.\.venv\Scripts\python.exe -m src.experiments.baselines

# 2. Multi-Agent & Hybrid Ablation M1..M5 (che do Rule 0-token)
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode rule

# 3. Leave-One-Agent-Out Component Ablation
.\.venv\Scripts\python.exe -m src.experiments.agent_ablation

# 4. Track B (BCTC Point-in-Time 31Q vs 56Q) & Event Study & Kiem dinh Thong ke
.\.venv\Scripts\python.exe -m src.experiments.track_b_fundamental
.\.venv\Scripts\python.exe -m src.eventstudy.car
.\.venv\Scripts\python.exe -m src.reporting.significance
.\.venv\Scripts\python.exe -m src.reporting.bm02_alignment

# 5. Mo phong So lenh HOSE (1B -> 50B VND), LOB Bot & Tai khoan Gia lap 500M VND
.\.venv\Scripts\python.exe -m src.exchange.execution_sim
.\.venv\Scripts\python.exe -m src.exchange.lob_bot_experiment
.\.venv\Scripts\python.exe -m src.experiments.paper_trading_eval --capital 500000000 --max-dates 60

# 6. Bot Tu hoc Nhan qua 0-token (OnlineHedge), Debate+Veto Rule & Tong hop Bao cao BM02
.\.venv\Scripts\python.exe -m src.experiments.self_learning --offline-only
.\.venv\Scripts\python.exe -m src.experiments.debate_veto_benchmark --offline-only
.\.venv\Scripts\python.exe -m src.reporting.build_final_report
```

### 4.5. Bước 3 — Chạy Live LLM, Bot Tự học (`M6`) & Tranh biện Đa vòng (`M7`) (`--mode llm`)
*(Yêu cầu đã điền `GEMINI_API_KEY` trong `.env` hoặc chạy `ollama serve` cục bộ)*
```powershell
# Chay thu nghiem an toan 5 ky truoc (doc cache SHA-256 neu da chay)
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --anonymize --pit-fundamentals strict31 --output-suffix v2_pit31 --max-dates 5

# Chay du 60 ky OOS cho M6 Self-Learning (~287 VND neu khong co cache)
.\.venv\Scripts\python.exe -m src.experiments.self_learning --provider gemini --model gemini-3.1-flash-lite --max-dates 60

# Doi chieu Single-Pass vs Multi-Round Debate + Risk Veto (R1 + R2)
.\.venv\Scripts\python.exe -m src.experiments.debate_veto_benchmark --provider gemini --model gemini-3.1-flash-lite --max-dates 60 --run-r2

# Kiem toan Hallucination, Ro ri ma & Chan doan xep hang LLM vs Rule
.\.venv\Scripts\python.exe -m src.reporting.llm_audit
.\.venv\Scripts\python.exe -m src.reporting.llm_rank_diagnostics
```

### 4.6. Bước 4 — Xem Tận mắt AI Giao dịch (Interactive HTML5 Trading Room & Terminal Replay)
```powershell
# Tai tao HTML5 Trading Room & xem 5 chu ky gan nhat tren Terminal
.\.venv\Scripts\python.exe -m src.experiments.watch_ai_trading --strategy v2_pit31 --cycles 5 --delay 0.5

# Mo giao dien tuong tac tren trinh duyet (Play / Pause / Tua tung phien 60 ky OOS)
start .\outputs\paper_trading\ai_trading_live_replay.html
```

### 4.7. Bước 5 — Chạy Bot Thời Gian Thực Tự Động Cập Nhật (OHLCV + Tin tức + BCTC + Sự kiện)
```powershell
# Lua chon A: Chay 1 lan o che do 0-token an toan (van dong bo OHLCV & Tin tuc moi nhat)
.\.venv\Scripts\python.exe -m src.live.realtime_bot --once --offline-hedge

# Lua chon B: Chay 1 lan voi LLM Compact (~925 tokens ≈ ~4.6 VND/lan, tu dong fallback ve 0-token neu het quota)
.\.venv\Scripts\python.exe -m src.live.realtime_bot --once --provider gemini --model gemini-3.1-flash-lite --max-new-news 15

# Lua chon C: Chay offline hoan toan (khong goi mang, chi dung du lieu data/live/ da dong bo)
.\.venv\Scripts\python.exe -m src.live.realtime_bot --once --offline-hedge --skip-sync

# Lua chon D: Chay Daemon dinh ky moi 60 phut (Ctrl+C de dung an toan)
.\.venv\Scripts\python.exe -m src.live.realtime_bot --daemon --interval-minutes 60 --provider gemini --model gemini-3.1-flash-lite

# Hoac dung script tu dong hang ngay (co the gan vao Windows Task Scheduler luc 15:15 Thu 2 - Thu 6)
powershell -ExecutionPolicy Bypass -File .\scripts\run_live_bot_daily.ps1

# Mo Live Dashboard & Khuyen nghi danh muc hien tai
start .\outputs\live_bot\live_dashboard.html
```

### 4.8. Bước 6 — Khởi chạy Web App Đề xuất Đầu tư, Tranh biện Bull/Bear & Chatbot AI
Giao diện web tương tác 100% tiếng Việt kết hợp bảng xếp hạng 7 ngân hàng, **P0 Vol-Target Guard**, phân bổ lô 100 theo vốn/khẩu vị rủi ro, **bot tự động thu thập đa nguồn** (CafeF OHLCV/CBTT/RSS/BCTC/Sự kiện, Vietstock RSS, VnExpress RSS định kỳ mỗi 30 phút không cần bấm tay), biểu đồ tương tác `30P–180P`, **khung Tranh biện Bull vs Bear (2 vòng) & Kiểm duyệt Rủi ro Veto trực tiếp**, và **Chatbot Tư vấn Đầu tư AI thu gọn ở góc màn hình** (hỗ trợ Gemini LLM + fallback 0-token tự động):
```powershell
.\.venv\Scripts\python.exe -m src.web.server --host 127.0.0.1 --port 8501 --auto-sync-minutes 30 --open-browser
# Hoac chay nhanh bang script:
powershell -ExecutionPolicy Bypass -File .\scripts\run_advisor_web.ps1
```
> Mở trình duyệt tại `http://127.0.0.1:8501/`.

### 4.9. Bước 7 — Tiện ích Chrome/Edge `CafeF AI Digest` & Đẩy Thông báo về Điện thoại
Tiện ích mở rộng **Manifest V3** nằm tại [`extension/cafef-apple-digest/`](extension/cafef-apple-digest/) gom gọn thông báo CafeF kiểu Apple Intelligence kèm đề xuất đầu tư Multi-Agent và hỗ trợ gửi thông báo về iPhone/Android qua **ntfy** hoặc **Telegram**:
1. Chạy backend server như mục 4.8 (`http://127.0.0.1:8501`).
2. Mở `chrome://extensions` (hoặc `edge://extensions`) → bật **Developer mode** → **Load unpacked** → chọn thư mục `extension/cafef-apple-digest`.
3. Mở biểu tượng 📱 trong Extension (hoặc tab Tin tức trên Web App) để điền `ntfy Topic` (30 giây trên iOS/Android) hoặc `Telegram Bot Token + Chat ID` → nhấn **📱 Gửi về ĐT**.
> Hướng dẫn chi tiết: [`docs/CAFEF_EXTENSION_GUIDE_VI.md`](docs/CAFEF_EXTENSION_GUIDE_VI.md)

### 4.10. Bước 8 — Tối ưu P0 (Chống p-hacking) & Cài lịch Forward-Test Hàng ngày
```powershell
# Chay nghien cuu P0 Volatility Targeting & Turnover Control (hieu chinh chat <= 2025-12-31)
.\.venv\Scripts\python.exe -m src.experiments.p0_optimization
.\.venv\Scripts\python.exe -m src.reporting.build_final_report

# Kiem tra / Cai dat lich tu dong chay Live Bot 15:15 Thu 2 - Thu 6 (Windows Task Scheduler)
powershell -ExecutionPolicy Bypass -File .\scripts\install_live_bot_task.ps1 -Action Status
powershell -ExecutionPolicy Bypass -File .\scripts\install_live_bot_task.ps1 -Action Install
```

### 4.11. Chạy bằng Docker (`docker: env`) & Quy trình `Local -> Google Colab --(output)--> Web`
```powershell
# 1. Tạo file .env từ mẫu (tuỳ chỉnh LLM_PROVIDER / LLM_MODEL / OLLAMA_BASE_URL / GEMINI_API_KEY)
Copy-Item .env.example .env

# 2. Build & chạy Web App bằng Docker Compose (giữ bền dữ liệu ./data/live, ./outputs, ./.cache/llm)
docker compose up -d --build
# Mở http://127.0.0.1:8501/
```
**Kết nối Google Colab GPU (`notebooks/01_live_llm_colab_t4.ipynb`) về Web Docker:**
- **Mode A (Live Tunnel):** Chạy Ô 1 → Ô 4 trên Colab GPU (`qwen2.5:7b` trên T4 hoặc `qwen2.5:14b` trên L4/A100), copy 3 dòng `LLM_PROVIDER=ollama`, `LLM_MODEL=...`, `OLLAMA_BASE_URL=https://xxxx.trycloudflare.com` vào `.env` rồi chạy `docker compose up -d` (hoặc dán thẳng vào mục **Mô hình AI** ở thanh bên Web).
- **Mode B (Batch Output Zip):** Đặt `RUN_BATCH = True` ở Ô 5 trên Colab để tải `colab_outputs.zip`, sau đó bấm **Nhập output Colab (.zip)** ngay ở thanh bên Web (hoặc giải nén vào `./outputs/` rồi gọi `POST /api/reload`).

---

## 5. Bản đồ Tài liệu Dự án

- [`outputs/tables/BM02_FINAL_RESEARCH_SUMMARY.md`](outputs/tables/BM02_FINAL_RESEARCH_SUMMARY.md): Báo cáo tổng hợp toàn bộ 9 phần số liệu thực nghiệm BM02.
- [`docs/PIPELINE_RUNBOOK.md`](docs/PIPELINE_RUNBOOK.md): Runbook chi tiết từng giai đoạn `1..17` và bảng ánh xạ Input/Output.
- [`outputs/paper_trading/PAPER_TRADING_EVALUATION_REPORT.md`](outputs/paper_trading/PAPER_TRADING_EVALUATION_REPORT.md): Phân tích tài khoản giả lập `500 triệu VND` và tiến độ học `Early vs Late`.
- [`outputs/live_bot/live_investment_brief.md`](outputs/live_bot/live_investment_brief.md): Khuyến nghị phân bổ danh mục & dữ liệu đồng bộ mới nhất của Live Bot.
- [`docs/OPTIMIZATION_ROADMAP_VI.md`](docs/OPTIMIZATION_ROADMAP_VI.md), [`docs/PROJECT_FILE_MAP.md`](docs/PROJECT_FILE_MAP.md), [`docs/FINANCIAL_REPORT_COLLECTOR_VI.md`](docs/FINANCIAL_REPORT_COLLECTOR_VI.md).
