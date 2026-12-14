# NCKH — Dự Báo Cổ Phiếu Ngân Hàng Việt Nam Bằng Hệ Thống Đa Tác Tử (LLM Multi-Agent & Regime-Gated ML)

**Tác giả / GitHub:** [NamDucDoan121106](https://github.com/NamDucDoan121106) | **Repository:** [vn-banking-llm-agents](https://github.com/NamDucDoan121106/vn-banking-llm-agents)  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NamDucDoan121106/vn-banking-llm-agents/blob/main/notebooks/01_live_llm_colab_t4.ipynb)  
**Danh mục nghiên cứu:** 7 ngân hàng thương mại niêm yết sàn HOSE (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) + chỉ số tham chiếu `VN-Index`  
**Khung thời gian dữ liệu:** `2020-01-02` → `2026-09-30` (1.681 phiên giao dịch, 11.762 quan sát OHLCV, 5.965 bản tin tài chính Point-in-Time, 56 quý BCTC hợp nhất).

---

## 1. Kiến trúc hệ thống & Kỷ luật chống rò rỉ dữ liệu (Zero Look-Ahead)

Dự án kết hợp mô hình Học máy chuẩn hóa chéo (**Cross-Sectional ML Prior**) với hệ thống Đa tác tử (**Technical, PIT Fundamental, PIT News Sentiment, VN-Index Market Regime, và Portfolio Judge Agent**) trên bộ mô phỏng vi cấu trúc sàn **HOSE**:

1. **Đồng bộ thời gian nghiêm ngặt (`AFTER_MARKET_CLOSE_T`)**: Mọi đặc trưng kỹ thuật, chế độ thị trường và tin tức (lọc `published_at <= 16:00:00+07:00`) tại phiên $t$ chỉ được phép tạo lệnh khớp tại giá mở cửa phiên kế tiếp `Open[t+1]`.
2. **Purged Walk-Forward Validation**: 10 folds mở rộng (`2022-01-13` → `2026-09-30`, 1.172 phiên Out-of-Sample), tự động loại bỏ (`purge = 5` phiên = 35 dòng/fold) mọi mẫu huấn luyện có nhãn chồng lấn sang kỳ kiểm định.
3. **Vi cấu trúc thị trường chứng khoán Việt Nam (HOSE)**:
   - Danh mục Long-only, chu kỳ thanh toán **T+2.5** (`min_holding_sessions = 3`).
   - Tự động từ chối khớp lệnh khi cổ phiếu khóa trần/sàn (`±6.9%`) hoặc mất thanh khoản (`Volume = 0`).
   - Phí giao dịch thực tế: Mua `15 bps` + Bán `25 bps` (gồm thuế chuyển nhượng `0.10%`) + Trượt giá `5 bps`/chiều (tổng `50 bps` khứ hồi).

---

## 2. Kết quả thực nghiệm Out-of-Sample (2022-01-13 → 2026-09-30, 1.172 phiên)

### 2.1. Nghiên cứu cắt lớp Đa tác tử (Ablation Study `M1..M5`, `top_k = 3`)
Nguồn xuất tự động: `outputs/tables/multi_agent_ablation_metrics.csv`

| Chiến lược | Tổng lợi suất | CAGR | Sharpe | Sortino | Max Drawdown | Calmar | Vượt trội vs VNI | Số lệnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VN-Index Benchmark** | +18.22% | +3.65% | 0.129 | — | — | — | 0.00% | — |
| **M1: Buy & Hold 7 Banks** | +45.30% | +8.37% | 0.331 | 0.455 | -41.90% | 0.200 | +27.08% | 7 |
| **M2: ML Logistic (Raw PosFilter)** | +14.60% | +2.97% | 0.114 | 0.160 | -43.07% | 0.069 | -3.62% | 576 |
| **M3: ML + Regime + Hysteresis** | +29.87% | +5.78% | 0.245 | 0.349 | -31.14% | 0.186 | +11.65% | 521 |
| **M4: Multi-Agent Specialists Only** | +2.03% | +0.43% | -0.072 | -0.099 | -32.39% | 0.013 | -16.19% | 928 |
| **M5: Hybrid ML + Multi-Agent (Đề xuất)** | **+54.55%** | **+9.81%** | **0.477** | **0.693** | **-31.04%** | **0.316** | **+36.33%** | **535** |

> **Nhận xét khoa học:** Sự kết hợp cộng hưởng trong **M5** (`top_k = 3` cân bằng giữa tín hiệu xếp hạng và đa dạng hóa danh mục) vượt trội hơn cả khi chỉ dùng ML + Regime (**M3**: +29.87%) lẫn khi chỉ dùng các tác tử chuyên gia (**M4**: +2.03%), đồng thời đánh bại danh mục thụ động **Buy & Hold 7 Ngân hàng (M1)** trên mọi thước đo hiệu quả điều chỉnh rủi ro (`Sharpe +0.477 vs +0.331`, `Sortino +0.693 vs +0.455`, `Calmar 0.316 vs 0.200`, giảm sụt giảm vốn tối đa hơn `10.8 điểm phần trăm` từ `-41.90%` xuống `-31.04%`).

### 2.2. Kiểm định độ nhạy chi phí giao dịch (`30 / 50 / 80 bps` khứ hồi) & nồng độ danh mục (`top_k`)
Nguồn: `outputs/tables/cost_sensitivity_summary.csv`, `outputs/tables/topk_sensitivity_summary.csv`
- **30 bps khứ hồi (Phí ưu đãi):** `M5` đạt **+70.71%** (`Sharpe = 0.611`, `Calmar = 0.413`).
- **50 bps khứ hồi (Chuẩn HOSE cơ sở):** `M5` đạt **+54.55%** (`Sharpe = 0.477`, `Calmar = 0.316`).
- **80 bps khứ hồi (Stress-test trượt giá cao):** `M5` vẫn duy trì lãi **+33.15%** (`Sharpe = 0.276`), trong khi `M2` không có kiểm soát đảo danh mục rơi xuống `-13.41%`.
- **Độ nhạy đa dạng hóa `top_k` (`M5`, 50 bps):** `K = 2` đạt **+46.94%** (`Sharpe = 0.400`, `MaxDD = -31.14%`), `K = 3` đạt đỉnh **+54.55%** (`Sharpe = 0.477`, `MaxDD = -31.04%`, `Calmar = 0.316`), `K = 4` đạt **+46.75%** (`Sharpe = 0.413`, `MaxDD = -32.54%`).

### 2.3. Đối chứng Live LLM Out-of-Sample (60 kỳ rebalance: 2025-07-22 → 2026-09-29, 297 phiên)
Nguồn xuất tự động: `outputs/tables/multi_agent_live_llm_benchmark.csv`, `outputs/tables/live_llm_vs_rule_rank_diagnostics.csv`, biểu đồ `outputs/figures/multi_agent_live_llm_curves.png` và log suy luận `outputs/logs/multi_agent_traces_m5_llm.jsonl` (`420` traces; model `gemini-3.1-flash-lite` cho cả Specialists và Judge).

| Chiến lược (cùng cửa sổ 297 phiên) | Tổng lợi suất | CAGR | Sharpe | Sortino | Max Drawdown | Calmar | Số lệnh | Phí GD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VN-Index Benchmark** | +17.16% | — | — | — | — | — | — | — |
| **M1: Buy & Hold 7 Banks** | +6.38% | +5.39% | 0.215 | 0.306 | -21.65% | 0.249 | 7 | 0.20% |
| **M2: ML Logistic (PosFilter)** | -6.79% | -5.79% | -0.144 | -0.202 | -42.46% | -0.136 | 132 | 13.10% |
| **M3: ML + Regime + Hysteresis** | +7.62% | +6.43% | 0.255 | 0.364 | -30.92% | 0.208 | 120 | 8.51% |
| **M4: Multi-Agent (Rule)** | +9.56% | +8.06% | 0.317 | 0.464 | -27.55% | 0.292 | 175 | 12.02% |
| **M5: Hybrid ML + Multi-Agent (Rule)** | **+10.48%** | **+8.82%** | **0.350** | **0.503** | -31.14% | 0.283 | 117 | 8.44% |
| **M4: Multi-Agent (Live LLM)** | -23.44% | -20.27% | -1.290 | -1.651 | -32.18% | -0.630 | 163 | 8.55% |
| **M5: Hybrid ML + Multi-Agent (Live LLM)** | -7.27% | -6.20% | -0.310 | -0.421 | -31.82% | -0.195 | 125 | 9.41% |

> **Phát hiện thực nghiệm & chẩn đoán xếp hạng (`59` kỳ có `fwd5`):**
> - **Vai trò của ML Prior:** Ghép tín hiệu ML Prior giúp Live LLM cải thiện **+16.17 điểm phần trăm** (`M4_llm -23.44%` → `M5_llm -7.27%`, Sharpe `-1.290` → `-0.310`, giảm số lệnh `163` → `125`).
> - **Chất lượng xếp hạng (`live_llm_vs_rule_rank_diagnostics.csv`):** `M5_llm` đạt `meanRankIC = -0.1021` (`t = -1.90`, `hit = 38.98%`, `top2_excess_5d = -0.2855%`, `techRankIC = -0.0785`) thấp hơn `M5_rule` (`meanRankIC = -0.0630`, `t = -1.18`, `hit = 42.37%`, `top2_excess_5d = -0.0441%`, `techRankIC = -0.0200`) do LLM zero-shot nhẹ vẫn có xu hướng đuổi đà ngắn hạn và phân bổ hành động thận trọng/do dự hơn (`BUY: 76, HOLD: 164, REDUCE: 180` so với `BUY: 120, HOLD: 59, REDUCE: 241`).
> - **Toàn vẹn khoa học:** Giữ nguyên toàn bộ kết quả OOS thực tế và không tinh chỉnh ngược prompt sau khi quan sát tập kiểm định nhằm tránh p-hacking.

---

## 3. Cài đặt & Vận hành nhanh (Windows PowerShell)

```powershell
# 1. Cài đặt phụ thuộc vào môi trường ảo .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check

# 2. Kiểm tra biến môi trường (.env) và chạy toàn bộ Unit Tests
.\.venv\Scripts\python.exe -m src.utils.check_env
.\.venv\Scripts\python.exe -m pytest -q

# 3. Chạy trọn bộ thực nghiệm Track A, Multi-Agent, Track B (BCTC PIT), Event Study & Kiểm định thống kê
.\.venv\Scripts\python.exe -m src.experiments.baselines
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode rule
.\.venv\Scripts\python.exe -m src.experiments.track_b_fundamental
.\.venv\Scripts\python.exe -m src.eventstudy.car
.\.venv\Scripts\python.exe -m src.reporting.significance
```

### Chạy chế độ Suy luận LLM Thực Tế (`--mode llm` với Ollama GPU hoặc Gemini/OpenAI/Claude)
Sau khi điền `GEMINI_API_KEY` thật vào `.env` hoặc khởi chạy `ollama serve` (xem notebook `notebooks/00_setup.ipynb` cho Google Colab GPU T4). Pipeline đã tích hợp SHA-256 Disk Cache tại `.cache/llm/` để chạy tiếp khi gián đoạn và cơ chế fail-fast khi hết quota ngày (`LLMQuotaExhaustedError`):
```powershell
# Chạy thử 5 kỳ rebalance gần nhất (có lưu SHA-256 Disk Cache tại .cache/llm/ và JSONL trace)
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --max-dates 5

# Mở rộng lên 60 kỳ OOS (giai đoạn 2025-2026) và chạy chẩn đoán xếp hạng Rule vs Live LLM
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --max-dates 60
.\.venv\Scripts\python.exe -m src.reporting.llm_rank_diagnostics
```

---

## 4. Bản đồ Tài liệu Dự án (`docs/`)

- `docs/PIPELINE_RUNBOOK.md`: Thứ tự chạy từng stage, bảng input/output và quy tắc bảo toàn dữ liệu.
- `docs/OPTIMIZATION_ROADMAP_VI.md`: Báo cáo chẩn đoán kỹ thuật chuyên sâu, so sánh trước/sau tối ưu và hướng dẫn mở rộng.
- `docs/PROJECT_FILE_MAP.md`: Giải thích vai trò các phân vùng dữ liệu `data/research/`, `outputs/quality/`, `archive/patches/`.
- `docs/FINANCIAL_REPORT_COLLECTOR_VI.md`: Hướng dẫn sử dụng module quét và tải PDF BCTC từ cổng IR chính thức của 7 ngân hàng.
