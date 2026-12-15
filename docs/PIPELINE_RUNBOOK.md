# Runbook — Quy Trình Vận Hành Toàn Bộ Pipeline Nghiên Cứu & Bot Thời Gian Thực (Cập nhật 15/12/2026)

Tất cả các lệnh dưới đây chạy từ thư mục gốc `C:\Users\USER\Downloads\28102026` trên Windows PowerShell bằng môi trường ảo `.venv` (`.\.venv\Scripts\python.exe`).

---

## A. Kiểm tra nhanh môi trường, bảo mật & kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.utils.check_env
.\.venv\Scripts\python.exe -m pytest -q
```
> **Kiểm tra an toàn Git trước khi commit:**
> ```powershell
> git check-ignore -v .env outputs/cache outputs/nckh_v2_local data/live
> ```
> Nếu bất kỳ tệp `.env` hoặc cache nào không được `.gitignore` chặn, dừng lại và kiểm tra ngay trước khi push.

---

## B. Kiến trúc Pipeline Đầy Đủ (Giai đoạn `1 → 17`)

| Giai đoạn | Lệnh thực thi / Module | Đầu vào chính | Đầu ra chính |
|---|---|---|---|
| **1. Kiểm toán dữ liệu gốc** | `python nckh_vnstock6_baseline_audit.py` | `data/research/*.parquet` | `outputs/migration_baseline_audit/<ts>/` |
| **2. Đặc trưng Kỹ thuật v1.1** | `python -m src.features.technical` | `data/research/market_merged.parquet` | `data/research/technical_features_v1_1.parquet` |
| **3. Tin tức PIT & Cấu trúc (CafeF)** | `python -m src.data.news --collect` / `python build_news_structured.py` | CafeF Symbol AJAX API + Cache LLM | `data/research/news_clean.parquet`, `news_structured_pit.parquet` |
| **4. Track A: Walk-Forward ML Baselines** | `python -m src.experiments.baselines` | `technical_features_v1_1.parquet` | `outputs/tables/track_a_baseline_metrics.csv`, `track_a_oos_predictions.parquet` |
| **5. Multi-Agent & Hybrid (`M1..M5`, Rule)** | `python -m src.experiments.multi_agent --mode rule` | `technical_features_v1_1.parquet`, `track_a_oos_predictions.parquet`, `news_structured_pit.parquet` | `outputs/tables/multi_agent_ablation_metrics.csv`, `multi_agent_decisions_m5.csv` |
| **6. Multi-Agent Live LLM (`v2_pit31`)** | `python -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --anonymize --pit-fundamentals strict31 --output-suffix v2_pit31 --max-dates 60` | Như trên + API Key (`.env`) / Ollama GPU | `outputs/tables/multi_agent_live_llm_v2_pit31_benchmark.csv`, `multi_agent_decisions_m5_llm_v2_pit31.csv`, `outputs/logs/multi_agent_traces_m5_llm_v2_pit31.jsonl` |
| **7. Track B: BCTC Point-in-Time (31Q vs 56Q)** | `python -m src.experiments.track_b_fundamental` | `banking_features_pit_final_v12.parquet` + Stage 3 Official Register | `outputs/tables/track_b_fundamental_ablation.csv` |
| **8. Event Study (BCTC & Tin tức Cấu trúc)** | `python -m src.eventstudy.car` | `market_merged.parquet`, `news_structured_pit.parquet`, Stage 3 Register | `outputs/tables/event_study_summary.csv`, `event_study_structured_news_summary.csv`, `outputs/figures/event_study_car.png` |
| **9. Kiểm định Thống kê & Độ nhạy Phí** | `python -m src.reporting.significance` | Kết quả OOS `M1..M5` | `outputs/tables/statistical_significance_summary.csv`, `regime_attribution_summary.csv`, `cost_sensitivity_summary.csv` |
| **10. Chẩn đoán xếp hạng Live LLM vs Rule** | `python -m src.reporting.llm_rank_diagnostics` | `technical_features_v1_1.parquet`, `multi_agent_decisions_m5*.csv` | `outputs/tables/live_llm_vs_rule_rank_diagnostics.csv`, `live_llm_topk_apples_to_apples.csv` |
| **11. Leave-One-Agent-Out Ablation** | `python -m src.experiments.agent_ablation` | Full OOS 1.172p & Track B 31Q 414p | `outputs/tables/agent_component_ablation.csv`, `outputs/figures/agent_component_ablation.png` |
| **12. BM02 Alignment (3 lớp & Val/Test)** | `python -m src.reporting.bm02_alignment` | `track_a_oos_predictions.parquet`, `news_structured_pit.parquet` | `outputs/tables/bm02_3class_classification_metrics.csv`, `bm02_val2025_vs_test2026_split.csv`, `bm02_event_study_integration_ablation.csv` |
| **13. Kiểm toán Hallucination & Chi phí LLM** | `python -m src.reporting.llm_audit` | Traces `v1`, `v2`, `v2_pit31`, `qwen2.5:3b` | `outputs/tables/llm_limitations_audit.csv` |
| **14. Bot Tự học Nhân quả (`M6`, -91.8% tokens)** | `python -m src.experiments.self_learning --offline-only` (hoặc bỏ cờ để chạy LLM) | `technical_features_v1_1.parquet`, `track_a_oos_predictions.parquet`, `news_structured_pit.parquet` | `outputs/tables/self_learning_token_efficiency_benchmark.csv`, `outputs/memory/self_learning_bot_memory.json`, `outputs/figures/self_learning_bot_analysis.png` |
| **15. Sổ lệnh HOSE LOB & Microstructure Bot** | `python -m src.exchange.execution_sim`; `python -m src.exchange.lob_bot_experiment` | `technical_features_v1_1.parquet`, `multi_agent_decisions_m5*.csv` | `outputs/tables/hose_lob_execution_stress_test.csv`, `lob_microstructure_bot_benchmark.csv`, `outputs/figures/hose_lob_execution_demo.png` |
| **16. Tài khoản Giả lập 500M VND & Visual Replay** | `python -m src.experiments.paper_trading_eval`; `python -m src.experiments.watch_ai_trading` | Quyết định `M1/Random/LLM_v1/v2_pit31/M6` | `outputs/paper_trading/account_comparison_500m_vnd.csv`, `ai_trading_live_replay.html`, `outputs/figures/paper_trading_500m_dashboard.png` |
| **17. Tổng hợp Báo cáo BM02 & Bot Thời gian thực** | `python -m src.reporting.build_final_report`; `python -m src.live.realtime_bot --once` | Toàn bộ bảng `outputs/tables/*.csv`; CafeF Live API (`data/live/`) | `outputs/tables/BM02_FINAL_RESEARCH_SUMMARY.md`; `outputs/live_bot/live_dashboard.html`, `live_investment_brief.md` |

---

## C. Nguyên tắc Bảo toàn Khoa học & An toàn Vận hành

1. **Tách biệt tuyệt đối Dữ liệu Nghiên cứu (`data/research/`) và Dữ liệu Thời gian thực (`data/live/`)**:
   - Tập nghiên cứu BM02 (`2020-01-02 → 2026-09-30`) được giữ bất biến để mọi kiểm định trong báo cáo có thể tái lập chính xác.
   - `src.live.data_updater` chỉ sao chép và nối dài dữ liệu thực tế từ CafeF (`PriceHistory.ashx`, `CafeFSymbolNewsClient`, BCTC công bố mới) vào `data/live/`.
2. **Không rò rỉ tương lai (`Zero Look-ahead`)**:
   - Mọi đặc trưng tại ngày $t$ có `feature_timestamp = AFTER_MARKET_CLOSE_T`, quyết định tại $t$ chỉ khớp lệnh tại `Open[t+1]` và giữ tối thiểu `>= 3` phiên theo chuẩn **T+2.5** sàn HOSE.
   - Purged Walk-Forward luôn tách `horizon_h = 5` phiên giữa Train và Test (`assert_labels_no_overlap`).
   - Tin tức chỉ tính hợp lệ khi `published_at <= 16:00:00+07:00`; BCTC Track B1 chỉ hiệu lực sau `session > publication_date`.
   - `OnlineRegimeHedgeLearner` và `EpisodicReflectionMemory` chỉ học từ lệnh đã có `settle_date <= as_of`.
3. **An toàn Chi phí Token & Tự động Phục hồi**:
   - Luôn ưu tiên chạy `--offline-only` hoặc `--offline-hedge` khi kiểm tra kỹ thuật.
   - Khi chạy với Gemini API (`--provider gemini --model gemini-3.1-flash-lite`), `scripts/run_live_bot_daily.ps1` và `src.live.realtime_bot` sẽ tự động chuyển về `OnlineHedge (0 token)` nếu gặp lỗi hết quota (`LLMQuotaExhaustedError`).
4. **Chuẩn đơn vị giá HOSE**:
   - `data/research/market_merged.parquet` và `data/live/live_market_merged.parquet` lưu OHLC cổ phiếu theo **nghìn VND** (ví dụ `22.95 = 22,950 VND`), `Volume` theo **cổ phiếu**. Các engine khớp lệnh (`src/exchange/`, `src/live/realtime_bot.py`) tự động nhân `1000.0` khi tính giá trị VND và làm tròn lô 100 cổ phiếu.
