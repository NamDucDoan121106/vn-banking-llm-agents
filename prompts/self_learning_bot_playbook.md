# Playbook Hướng dẫn Bot Tự học & Tối ưu Hóa Token (HOSE 7-Bank Multi-Agent)

Tài liệu này là **hướng dẫn vận hành chuẩn hóa (Production Playbook)** giúp Bot vừa **tự học nhân quả từ sai lầm quá khứ (Causal Self-Learning)** vừa **cắt giảm ~80–85% lượng token/chi phí LLM** so với kiến trúc đa tác tử gọi nhiều lượt JSON dài dòng (`v2_pit31`).

---

## 1. Sáu Quy tắc Vàng Tối ưu Hóa Token

1. **Đóng gói Bảng Pipe-Delimited (`|`) thay JSON đầu vào:** Thay vì lặp lại tên key JSON cho cả 7 cổ phiếu (~2.400 input tokens), toàn bộ 7 mã (`BANK_1..BANK_7`) được nén thành 7 dòng bảng `ID|m5%|s20%|s50%|rsi|z5|qPrior|mlL|mlN|fnd|nws|note` (~350–450 input tokens).
2. **Hội đồng Một Lượt (`Single-Pass Council`):** Chuyên gia Kỹ thuật, Cơ bản PIT (`strict31`), Tin tức cấu trúc PIT (`news_structured_pit.parquet`) và Chế độ thị trường chạy hoàn toàn cục bộ (`0 token`); LLM chỉ thực hiện **1 lượt gọi/phiên tái cân bằng** với khóa JSON 1–2 ký tự (`{t, js, a, c, r}`).
3. **Suy ngẫm Định kỳ (`Periodic Reflection K=10`) có Trần Bộ nhớ 90 Token:** Không ghi nhật ký thô vào prompt. Mọi đánh giá kết quả giao dịch (`CHASE_LOSS`, `PULLBACK_WIN`, `EARNINGS_SELL_NEWS`, `FUND_CARRY_WIN`) thực hiện bằng Python **0 token**; LLM chỉ phản tỉnh mỗi **10 phiên đã tất toán** và chỉ giữ **tối đa 4 quy tắc Playbook (<= 18 từ/quy tắc)**.
4. **Học Trọng số Không Tốn Token (`OnlineRegimeHedgeLearner`):** Tự động cập nhật độ tin cậy từng kênh tín hiệu (`ML_Logistic`, `ML_MLP`, `Technical`, `Fundamental`, `News`) theo từng chế độ thị trường (`BULL_CALM`, `SIDEWAYS`, `BEAR_STRESS`, `BULL_VOLATILE`) bằng thuật toán Hedge lũy thừa từ `RankIC` thực tế.
5. **Tắt Thinking Budget khi Xuất JSON (`thinkingBudget=0`) & Cache Đĩa SHA-256:** Loại bỏ token suy nghĩ thừa của Flash model và tái sử dụng 100% cache khi kiểm thử lại.
6. **Ẩn danh Tuyệt đối (`BANK_1..BANK_7`):** Ngăn LLM suy đoán từ trí nhớ huấn luyện (*Profit Mirage*), giữ tỷ lệ rò rỉ mã thật = `0`.

---

## 2. Cấu trúc Prompt Nén Chuẩn

### System Prompt (~45 tokens)
```text
HOSE Banking Portfolio Council (5d horizon, T+2.5). Return JSON {d:[{t,js,a,c,r}]} for ALL IDs. js in [-1,1], c in [0,1], a in {B,H,R}, r<=10 words. Never leak real tickers.
```

### User Prompt (~380–450 tokens / phiên 7 ngân hàng)
```text
REG:BULL_CALM|CAP:1.00|VNIm20:+6.2%|TRUST[BULL_CALM]:L=0.45|N=0.25|T=0.14|F=0.11|W=0.05
RULES:
R1:Anchor ~75% on qPrior (causal ML + Hedge weights); limit discretionary shift to +-0.25.
R2:Fade 5d spike chasers (z5>+0.8 or RSI>68); HOSE banks mean-revert over 5 sessions.
R3:Use fnd when VERIFIED_PIT, otherwise ignore it; never infer missing fundamentals.
R4:Do not double-penalize market regime or chase earnings-pop news bursts.
ID|m5%|s20%|s50%|rsi|z5|qPrior|mlL|mlN|fnd|nws|note
BANK_1|+1.2|+2.5|+4.1|58|+0.4|+0.18|+0.22|+0.15|-|+0.00|-
...
```

---

## 3. Vòng lặp Tự học Nhân quả Point-in-Time (Zero Look-Ahead)

```text
[Ngày T] Dự đoán 7 mã -> Xếp vào hàng đợi (settle_date = label_available_date >= T + 6 phiên)
   │
   ▼ (CHỈ kích hoạt khi ngày hiện tại >= settle_date)
[Ngày T+6+] Python tất toán nhãn thực tế `target_excess_ret_5d`:
   ├──► OnlineRegimeHedgeLearner: Tính RankIC từng kênh -> cập nhật trọng số Hedge cho đúng `regime`
   ├──► EpisodicReflectionMemory (0 token): Gán nhãn CHASE_LOSS / PULLBACK_WIN / EARNINGS_SELL_NEWS
   └──► Mỗi 10 phiên đã tất toán: 1 LLM call nén Playbook (<= 4 luật) -> Lưu `outputs/memory/self_learning_bot_memory.json`
```

---

## 4. Lệnh Vận hành Thực tế

- **Chạy chế độ Không Tốn Token (`online_hedge` toàn 1.172 phiên) + Live Bot Siêu tiết kiệm Token (`llm_compact`, 60 phiên):**
  ```powershell
  $env:PYTHONIOENCODING="utf-8"
  .\.venv\Scripts\python.exe -m src.experiments.self_learning --provider gemini --model gemini-3.1-flash-lite --max-dates 60
  ```
- **Chạy Offline hoàn toàn `0 token` (nếu hết quota API hoặc chạy local hàng ngày):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.experiments.self_learning --offline-only
  ```
