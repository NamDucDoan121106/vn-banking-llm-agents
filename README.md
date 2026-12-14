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

### 2.1. Nghiên cứu cắt lớp Đa tác tử (Ablation Study `M1..M5`)
Nguồn xuất tự động: `outputs/tables/multi_agent_ablation_metrics.csv`

| Chiến lược | Tổng lợi suất | CAGR | Sharpe | Sortino | Max Drawdown | Calmar | Vượt trội vs VNI | Số lệnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VN-Index Benchmark** | +18.22% | +3.65% | 0.129 | — | — | — | 0.00% | — |
| **M1: Buy & Hold 7 Banks** | +45.30% | +8.37% | 0.331 | 0.455 | -41.90% | 0.200 | +27.08% | 7 |
| **M2: ML Logistic (Raw PosFilter)** | +8.03% | +1.67% | 0.064 | 0.089 | -42.46% | 0.039 | -10.19% | 468 |
| **M3: ML + Regime + Hysteresis** | +27.54% | +5.37% | 0.218 | 0.313 | -30.92% | 0.174 | +9.32% | 413 |
| **M4: Multi-Agent Specialists Only** | +14.38% | +2.93% | 0.082 | 0.117 | **-27.55%** | 0.106 | -3.84% | 683 |
| **M5: Hybrid ML + Multi-Agent (Đề xuất)** | **+46.94%** | **+8.63%** | **0.400** | **0.581** | **-31.14%** | **0.277** | **+28.72%** | **420** |

> **Nhận xét khoa học:** Sự kết hợp cộng hưởng trong **M5** vượt trội hơn cả khi chỉ dùng ML + Regime (**M3**: +27.54%) lẫn khi chỉ dùng các tác tử chuyên gia (**M4**: +14.38%), đồng thời đánh bại danh mục thụ động **Buy & Hold 7 Ngân hàng (M1)** trên mọi thước đo hiệu quả điều chỉnh rủi ro (`Sharpe +0.400 vs +0.331`, `Sortino +0.581 vs +0.455`, giảm sụt giảm vốn tối đa hơn `10.7 điểm phần trăm` từ `-41.90%` xuống `-31.14%`).

### 2.2. Kiểm định độ nhạy chi phí giao dịch (`30 / 50 / 80 bps` khứ hồi)
Nguồn: `outputs/tables/cost_sensitivity_summary.csv`
- **30 bps khứ hồi (Phí ưu đãi):** `M5` đạt **+62.33%** (`Sharpe = 0.530`, `Calmar = 0.371`).
- **50 bps khứ hồi (Chuẩn HOSE cơ sở):** `M5` đạt **+46.94%** (`Sharpe = 0.400`, `Calmar = 0.277`).
- **80 bps khứ hồi (Stress-test trượt giá cao):** `M5` vẫn duy trì lãi **+26.54%** (`Sharpe = 0.207`), trong khi `M2` không có kiểm soát đảo danh mục rơi xuống `-19.57%`.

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
Sau khi điền `GEMINI_API_KEY` thật vào `.env` hoặc khởi chạy `ollama serve` (xem notebook `notebooks/00_setup.ipynb` cho Google Colab GPU T4):
```powershell
# Chạy thử 5 kỳ rebalance gần nhất (có lưu SHA-256 Disk Cache tại .cache/llm/ và JSONL trace)
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-2.5-flash --max-dates 5

# Mở rộng lên 60 kỳ OOS (giai đoạn 2025-2026)
.\.venv\Scripts\python.exe -m src.experiments.multi_agent --mode llm --provider gemini --model gemini-2.5-flash --max-dates 60
```

---

## 4. Bản đồ Tài liệu Dự án (`docs/`)

- `docs/PIPELINE_RUNBOOK.md`: Thứ tự chạy từng stage, bảng input/output và quy tắc bảo toàn dữ liệu.
- `docs/OPTIMIZATION_ROADMAP_VI.md`: Báo cáo chẩn đoán kỹ thuật chuyên sâu, so sánh trước/sau tối ưu và hướng dẫn mở rộng.
- `docs/PROJECT_FILE_MAP.md`: Giải thích vai trò các phân vùng dữ liệu `data/research/`, `outputs/quality/`, `archive/patches/`.
- `docs/FINANCIAL_REPORT_COLLECTOR_VI.md`: Hướng dẫn sử dụng module quét và tải PDF BCTC từ cổng IR chính thức của 7 ngân hàng.
