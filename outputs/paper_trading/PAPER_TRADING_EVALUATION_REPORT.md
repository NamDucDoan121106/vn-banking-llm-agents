# BÁO CÁO TÀI KHOẢN GIẢ LẬP & ĐÁNH GIÁ HIỆU QUẢ TRAINING (500 TRIỆU VND)

- **Thời gian kiểm định thực chiến (Unseen OOS):** `2025-07-22` → `2026-09-30` (`297` phiên giao dịch, 60 kỳ tái cân bằng T+2.5).
- **Cơ chế khớp lệnh:** Sổ lệnh HOSE chuẩn bước giá, biên độ ±7%, lô 100 cổ phiếu, phí mua 0.15%, phí+thuế bán 0.25%, trượt giá nội sinh từ độ sâu sổ lệnh.

---

## 1. Sao kê Tài khoản Chính — Bot Tự học (`Acc4_SelfLearning_Bot_M6`)
- **Vốn gốc:** `500,000,000 VND`
- **Tổng tài sản ròng cuối kỳ (Ending NAV):** **`510,784,288 VND`**
- **Tiền mặt còn lại:** `384,904,288 VND` | **Giá trị cổ phiếu:** `125,880,000 VND`
- **Lợi nhuận ròng (Net Profit):** **`+10,784,288 VND` (`+2.16%`)** vs VN-Index `+17.16%`
- **Sharpe Ratio:** `+0.060` | **Max Drawdown:** `-29.42%`
- **Lãi/lỗ đã chốt (Realized):** `+12,064,288 VND` | **Đang mở (Unrealized):** `-1,280,000 VND`
- **Tổng phí giao dịch:** `38,500,712 VND` | **Trượt giá LOB trung bình:** `12.96 bps`
- **Tổng lệnh khớp:** `192` | **Lệnh bán chốt sổ:** `102` (Win rate: `45.10%`, Profit Factor: `1.11`)

### Vị thế Cổ phiếu Đang nắm giữ Cuối kỳ
| Ticker | Shares | Avg Cost (VND) | Last Close (VND) | Market Value (VND) | Unrealized PnL (VND) | Return (%) |
| --- | --- | --- | --- | --- | --- | --- |
| CTG | 2,100 | 30,000 | 30,000 | 63,000,000 | +0 | +0.00% |
| MBB | 3,200 | 20,050 | 19,650 | 62,880,000 | -1,280,000 | -2.00% |

### Sao kê Đối chứng — `Acc3_Trained_5Agent_LLM_v2_pit31`
- **Ending NAV:** **`537,348,230 VND`** | **Net Profit:** **`+37,348,230 VND` (`+7.47%`)** | **Sharpe:** `+0.251` | **Win Rate bán:** `32.10%` | **Profit Factor:** `1.23`.

### 10 Giao dịch Gần nhất (`Acc4_SelfLearning_Bot_M6`)
| Exec Date | Ticker | Side | Shares | VWAP (VND) | Gross (VND) | Fee (VND) | Realized PnL (VND) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-09-16 | TCB | SELL | 7,800 | 21,550 | 168,090,000 | 420,225 | +1,139,775 |
| 2026-09-16 | MBB | BUY | 4,300 | 20,050 | 86,215,000 | 129,322 | -129,322 |
| 2026-09-16 | VPB | BUY | 3,700 | 21,950 | 81,215,000 | 121,822 | -121,822 |
| 2026-09-23 | MBB | SELL | 4,200 | 20,050 | 84,210,000 | 210,525 | +2,954,475 |
| 2026-09-23 | VPB | SELL | 3,800 | 22,050 | 83,790,000 | 209,475 | +7,990,525 |
| 2026-09-23 | VCB | BUY | 2,800 | 58,900 | 164,920,000 | 247,380 | -247,380 |
| 2026-09-30 | MBB | SELL | 5,300 | 19,600 | 103,880,000 | 259,700 | -3,739,700 |
| 2026-09-30 | VCB | SELL | 2,800 | 58,200 | 162,960,000 | 407,400 | -2,367,400 |
| 2026-09-30 | VPB | SELL | 7,700 | 22,900 | 176,330,000 | 440,825 | +15,674,175 |
| 2026-09-30 | CTG | BUY | 2,100 | 30,000 | 63,000,000 | 94,500 | -94,500 |

---

## 2. Đánh giá Hiệu quả Training (5 Tài khoản Giả lập Đồng chuẩn)
| Account | Ending NAV (VND) | Net Profit (VND) | Return (%) | Sharpe | MaxDD (%) | Alpha vs Untrained (VND) | Gain vs LLM_v1 (VND) | Closed WinRate (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Acc0_BuyHold_7Banks | 531,740,135 | +31,740,135 | +6.35% | +0.213 | -21.34% | +107,267,465 | +112,616,322 | 0.00% |
| Acc1_Untrained_Random_Bot | 424,472,670 | -75,527,330 | -15.11% | -0.846 | -24.79% | +0 | +5,348,858 | 39.34% |
| Acc2_PreUpgrade_LLM_v1 | 419,123,812 | -80,876,188 | -16.18% | -0.729 | -36.31% | -5,348,858 | +0 | 40.28% |
| Acc3_Trained_5Agent_LLM_v2_pit31 | 537,348,230 | +37,348,230 | +7.47% | +0.251 | -28.69% | +112,875,560 | +118,224,418 | 32.10% |
| Acc4_SelfLearning_Bot_M6 | 510,784,288 | +10,784,288 | +2.16% | +0.060 | -29.42% | +86,311,618 | +91,660,475 | 45.10% |

---

## 3. Phân tích Tiến bộ Theo Thời gian (Nửa đầu Kỳ 1–30 vs Nửa sau Kỳ 31–60)
| Account | Phase | Window | PnL (VND) | Return (%) | Sharpe | MaxDD (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Acc1_Untrained_Random_Bot | Early_Dates_1_30 | `2025-07-22..2026-02-27` | -2,879,032 | -0.58% | -0.084 | -19.24% |
| Acc1_Untrained_Random_Bot | Late_Dates_31_60 | `2026-03-02..2026-09-30` | -61,623,298 | -12.68% | -1.782 | -12.68% |
| Acc2_PreUpgrade_LLM_v1 | Early_Dates_1_30 | `2025-07-22..2026-02-27` | -69,400,560 | -13.88% | -0.946 | -30.87% |
| Acc2_PreUpgrade_LLM_v1 | Late_Dates_31_60 | `2026-03-02..2026-09-30` | -2,467,628 | -0.59% | -0.189 | -6.77% |
| Acc3_Trained_5Agent_LLM_v2_pit31 | Early_Dates_1_30 | `2025-07-22..2026-02-27` | +88,113,168 | +17.62% | +0.997 | -24.23% |
| Acc3_Trained_5Agent_LLM_v2_pit31 | Late_Dates_31_60 | `2026-03-02..2026-09-30` | -37,654,938 | -6.55% | -1.095 | -9.60% |
| Acc4_SelfLearning_Bot_M6 | Early_Dates_1_30 | `2025-07-22..2026-02-27` | +75,703,612 | +15.14% | +0.881 | -26.46% |
| Acc4_SelfLearning_Bot_M6 | Late_Dates_31_60 | `2026-03-02..2026-09-30` | -54,413,325 | -9.63% | -1.323 | -14.17% |