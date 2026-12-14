# Runbook — Quy Trình Vận Hành Toàn Bộ Pipeline Nghiên Cứu (Cập nhật 14/12/2026)

Tất cả các lệnh dưới đây chạy từ thư mục gốc `C:\Users\USER\Downloads\28102026` trên Windows PowerShell bằng môi trường ảo `.venv`.

---

## A. Kiểm tra nhanh môi trường & kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.utils.check_env
.\.venv\Scripts\python.exe -m pytest -q
```

---

## B. Kiến trúc Pipeline từ Dữ liệu đến Kiểm định Kinh tế lượng

| Giai đoạn | Lệnh thực thi / Module | Đầu vào chính | Đầu ra chính |
|---|---|---|---|
| **1. Kiểm toán dữ liệu gốc** | `python nckh_vnstock6_baseline_audit.py` | `data/research/*.parquet` | `outputs/migration_baseline_audit/<ts>/` |
| **2. Đặc trưng Kỹ thuật v1.1** | `python -m src.features.technical` | `data/research/market_merged.parquet` | `data/research/technical_features_v1_1.parquet` |
| **3. Tin tức lịch sử PIT (CafeF)** | `python -m src.data.news --collect --max-pages 120` | CafeF Symbol AJAX API | `data/research/news_clean.parquet` (5.965 bài, 2020–2026) |
| **4. Track A: Walk-Forward ML Baselines** | `python -m src.experiments.baselines` | `technical_features_v1_1.parquet` | `outputs/tables/track_a_baseline_metrics.csv`, `track_a_oos_predictions.parquet` |
| **5. Multi-Agent & Hybrid Ablation (`M1..M5`)** | `python -m src.experiments.multi_agent --mode rule` | `technical_features_v1_1.parquet`, `track_a_oos_predictions.parquet`, `news_clean.parquet` | `outputs/tables/multi_agent_ablation_metrics.csv`, `multi_agent_decisions_m5.csv` |
| **6. Multi-Agent Live LLM (`Ollama/Gemini`)** | `python -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-3.1-flash-lite --judge-model gemini-3.1-flash-lite --max-dates 60` | Như trên + API Key / Ollama GPU | `outputs/tables/multi_agent_live_llm_benchmark.csv`, `multi_agent_decisions_m5_llm.csv`, `outputs/figures/multi_agent_live_llm_curves.png`, `outputs/logs/multi_agent_traces_m5_llm.jsonl`, `.cache/llm/*.json` |
| **7. Track B: BCTC Point-in-Time (31Q vs 56Q)** | `python -m src.experiments.track_b_fundamental` | `banking_features_pit_final_v12.parquet` + Stage 3 Official Register | `outputs/tables/track_b_fundamental_ablation.csv` |
| **8. Event Study (AR & CAR quanh ngày CBTT)** | `python -m src.eventstudy.car` | `market_merged.parquet` + Stage 3 Register | `outputs/tables/event_study_summary.csv` |
| **9. Kiểm định Thống kê & Độ nhạy Phí** | `python -m src.reporting.significance` | Kết quả OOS `M1..M5` | `outputs/tables/statistical_significance_summary.csv`, `regime_attribution_summary.csv`, `cost_sensitivity_summary.csv` |
| **10. Chẩn đoán xếp hạng Live LLM vs Rule** | `python -m src.reporting.llm_rank_diagnostics` | `technical_features_v1_1.parquet`, `multi_agent_decisions_m5*.csv` | `outputs/tables/live_llm_vs_rule_rank_diagnostics.csv` |

---

## C. Nguyên tắc bảo toàn tính toàn vẹn khoa học (Research Guardrails)

1. **Bất biến dữ liệu gốc (`data/raw/` & `data/research/`)**: Không chạy lại script tải OHLCV nếu không chủ đích cập nhật mẫu nghiên cứu mới; luôn sao lưu ra `backups/` trước khi làm mới bất kỳ bảng dữ liệu nào.
2. **Không rò rỉ tương lai (`Zero Look-ahead`)**:
   - Mọi đặc trưng tại ngày $t$ có `feature_timestamp = AFTER_MARKET_CLOSE_T`, quyết định tại $t$ chỉ khớp lệnh tại `Open[t+1]` và nắm giữ tối thiểu $\ge 3$ phiên theo chuẩn thanh toán **T+2.5** của sàn HOSE.
   - Walk-Forward bắt buộc purge `horizon_h = 5` phiên giữa tập huấn luyện và tập kiểm định (`assert_labels_no_overlap`).
   - Tin tức lọc nghiêm ngặt `published_at <= 16:00:00+07:00` tại ngày quyết định.
   - Báo cáo tài chính trong **Track B1** chỉ khả dụng từ **phiên giao dịch kế tiếp chặt (`session > publication_date`)** sau ngày công bố chính thức trên cổng IR/HOSE.
3. **Tương thích VNStock 5 & VNStock 6**:
   - Giữ ổn định `.venv` với `vnstock 5.2.1` cho toàn bộ dữ liệu `2020-01-01 → 2026-09-30`.
   - Khi mở rộng sang `vnstock 6.0.3+`, sử dụng lớp trung gian `src/data/vnstock_adapter.py` và khai báo khóa Open API môi giới (`SSI`, `DNSE`, `FHSC`, hoặc `TCBS`) trong `.env`.
