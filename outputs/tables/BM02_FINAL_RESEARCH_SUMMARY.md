# BÁO CÁO TỔNG HỢP KẾT QUẢ NGHIÊN CỨU KHOA HỌC (ĐỀ CƯƠNG BM02)

- **Thời điểm tổng hợp:** `2026-12-17 21:11:47`
- **Đề tài:** *Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán.*
- **Phạm vi cổ phiếu:** 7 ngân hàng niêm yết trên HOSE (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) giai đoạn `2020-01-02` → `2026-09-30`.

---

## 1. Kiểm định Dữ liệu & Kỷ luật Point-in-Time (PIT)

### 1.1. Dữ liệu Giá & Đặc trưng Kỹ thuật (`technical_features_v1_1.parquet`)
| ticker | rows | first_date | last_date | missing_feature_cells |
| --- | --- | --- | --- | --- |
| ACB | 1676 | 2020-01-02 | 2026-09-30 | 1095 |
| BID | 1681 | 2020-01-02 | 2026-09-30 | 853 |
| CTG | 1681 | 2020-01-02 | 2026-09-30 | 853 |
| MBB | 1681 | 2020-01-02 | 2026-09-30 | 854 |
| TCB | 1681 | 2020-01-02 | 2026-09-30 | 853 |
| VCB | 1681 | 2020-01-02 | 2026-09-30 | 853 |
| VPB | 1681 | 2020-01-02 | 2026-09-30 | 853 |

### 1.2. Dữ liệu BCTC Hợp nhất Chuẩn hóa V12 & Kiểm định Look-Ahead
| ticker | total_trading_days | matched_fundamental_days | first_available_fundamental_date | lookahead_leak_detected | audit_verdict |
| --- | --- | --- | --- | --- | --- |
| VCB | 1681 | 414 | 2025-02-03 | NO | PASS_NO_LEAKAGE |
| BID | 1681 | 405 | 2025-02-14 | NO | PASS_NO_LEAKAGE |
| CTG | 1681 | 405 | 2025-02-14 | NO | PASS_NO_LEAKAGE |
| MBB | 1681 | 405 | 2025-02-14 | NO | PASS_NO_LEAKAGE |
| ACB | 1676 | 405 | 2025-02-14 | NO | PASS_NO_LEAKAGE |
| TCB | 1681 | 405 | 2025-02-14 | NO | PASS_NO_LEAKAGE |
| VPB | 1681 | 405 | 2025-02-14 | NO | PASS_NO_LEAKAGE |

### 1.3. Tin tức & Công bố thông tin Point-in-Time (`news_structured_pit.parquet`)
- Tổng số tin sau lọc nhiễu chứng quyền (`CW`): **5,643** dòng.
- Phân bố trạng thái trích xuất: `{'PENDING_LLM_EXTRACTION': 3805, 'LLM_EXTRACTED': 1023, 'RULE_ROUTINE_ADMIN': 815}`.
- Phân bố quy tắc thời điểm hiệu lực (`effective_date`): `{'DATE_ONLY_CONSERVATIVE_NEXT_SESSION': 2357, 'AFTER_CLOSE_NEXT_SESSION': 1854, 'INTRADAY_BEFORE_CLOSE': 1239, 'NON_TRADING_DAY_NEXT_SESSION': 193}`.

---

## 2. Track A — Kết quả Mô hình Machine Learning Đối chứng (Walk-Forward OOS, 1.172 phiên)
| strategy | model | total_return | cagr | sharpe_ratio | max_drawdown | mean_rank_ic | hit_rate | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bmk_EW_Rebal5d | Benchmark | +52.09% | +9.43% | +0.371 | -41.86% | N/A | N/A | 1645 |
| Bmk_BuyHold_7Banks | Benchmark | +45.30% | +8.37% | +0.331 | -41.90% | N/A | N/A | 7 |
| ML_Ridge_Top2_Always | ML_Ridge | +16.38% | +3.31% | +0.147 | -53.44% | +0.0179 | 48.60% | 648 |
| ML_Ridge_Top2_PosFilter | ML_Ridge | +31.97% | +6.15% | +0.244 | -45.56% | +0.0179 | 48.60% | 605 |
| ML_Logistic_Top2_Always | ML_Logistic | +15.61% | +3.17% | +0.142 | -49.72% | +0.0212 | 51.83% | 641 |
| ML_Logistic_Top2_PosFilter | ML_Logistic | +8.03% | +1.67% | +0.064 | -42.46% | +0.0212 | 51.83% | 468 |
| ML_HistGB_Top2_Always | ML_HistGB | -32.49% | -8.10% | -0.282 | -52.88% | -0.0161 | 53.24% | 694 |
| ML_HistGB_Top2_PosFilter | ML_HistGB | -36.62% | -9.34% | -0.566 | -48.35% | -0.0161 | 53.24% | 231 |
| ML_XGBoost_Top2_Always | ML_XGBoost | -32.17% | -8.01% | -0.284 | -53.96% | -0.0214 | 47.07% | 691 |
| ML_XGBoost_Top2_PosFilter | ML_XGBoost | -18.16% | -4.22% | -0.166 | -44.48% | -0.0214 | 47.07% | 618 |
| ML_MLP_Top2_Always | ML_MLP | +3.38% | +0.72% | +0.060 | -47.99% | +0.0389 | 53.91% | 715 |
| ML_MLP_Top2_PosFilter | ML_MLP | +14.43% | +2.94% | +0.125 | -35.08% | +0.0389 | 53.91% | 505 |

> **Nghịch lý Hit-Rate vs Lợi nhuận ròng (Accuracy ≠ Net Profit):** Mô hình có tỷ lệ đoán đúng hướng cao nhất là `ML_MLP_Top2_Always` (`hit_rate=53.91%`) nhưng chỉ đạt Sharpe `+0.060` (`+3.38%`), trong khi `ML_Ridge_Top2_PosFilter` dẫn đầu hiệu quả ròng (`Sharpe=+0.244`, `+31.97%`) nhờ kiểm soát thứ bậc chéo (`RankIC`) và chi phí giao dịch.

### 2.2. Đánh giá Phân loại 3 Lớp Xu hướng (`UP / SIDEWAYS / DOWN`: Accuracy & Macro-F1)
| window | model | n_samples | accuracy_3class | macro_f1 | weighted_f1 | f1_down | f1_sideways | f1_up | binary_up_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full_OOS_2022_2026 | ML_Ridge | 8169 | 29.32% | 0.2505 | 0.2347 | 0.1333 | 0.4040 | 0.2143 | 57.82% |
| Test_2026 | ML_Ridge | 1239 | 26.55% | 0.2054 | 0.1779 | 0.0370 | 0.3860 | 0.1933 | 62.95% |
| Full_OOS_2022_2026 | ML_Logistic | 8169 | 33.92% | 0.3218 | 0.3215 | 0.4307 | 0.3193 | 0.2155 | 57.67% |
| Test_2026 | ML_Logistic | 1239 | 37.37% | 0.3481 | 0.3625 | 0.4841 | 0.3147 | 0.2453 | 64.25% |
| Full_OOS_2022_2026 | ML_HistGB | 8169 | 29.15% | 0.2198 | 0.1985 | 0.2218 | 0.4184 | 0.0193 | 62.70% |
| Test_2026 | ML_HistGB | 1239 | 25.99% | 0.1451 | 0.1156 | 0.0225 | 0.4128 | 0.0000 | 66.59% |
| Full_OOS_2022_2026 | ML_XGBoost | 8169 | 26.63% | 0.1479 | 0.1196 | 0.0086 | 0.4182 | 0.0167 | 62.50% |
| Test_2026 | ML_XGBoost | 1239 | 25.75% | 0.1424 | 0.1113 | 0.0000 | 0.4083 | 0.0190 | 66.75% |
| Full_OOS_2022_2026 | ML_MLP | 8169 | 35.79% | 0.3420 | 0.3447 | 0.4509 | 0.3106 | 0.2645 | 58.33% |
| Test_2026 | ML_MLP | 1239 | 37.77% | 0.3063 | 0.3207 | 0.5092 | 0.3589 | 0.0508 | 66.83% |
| Full_OOS_2022_2026 | M5_rule | 1638 | 37.67% | 0.3333 | 0.3474 | 0.4886 | 0.2016 | 0.3097 | 57.26% |
| Test_2026 | M5_rule | 252 | 43.25% | 0.3637 | 0.4121 | 0.5580 | 0.2093 | 0.3239 | 61.90% |
| Live_60Dates_2025_2026 | M5_llm_v1 | 413 | 34.62% | 0.3328 | 0.3494 | 0.4282 | 0.2742 | 0.2960 | 61.99% |
| Test_2026 | M5_llm_v1 | 252 | 36.90% | 0.3475 | 0.3730 | 0.4596 | 0.2740 | 0.3089 | 66.27% |
| Live_60Dates_2025_2026 | M5_llm_v2 | 413 | 33.66% | 0.3170 | 0.3371 | 0.4482 | 0.2551 | 0.2478 | 58.84% |
| Test_2026 | M5_llm_v2 | 252 | 34.52% | 0.3115 | 0.3346 | 0.4681 | 0.2877 | 0.1789 | 59.92% |
| Live_60Dates_2025_2026 | M5_llm_v2_pit31 | 413 | 30.75% | 0.3014 | 0.3165 | 0.3824 | 0.2452 | 0.2764 | 56.90% |
| Test_2026 | M5_llm_v2_pit31 | 252 | 29.76% | 0.2811 | 0.3048 | 0.4095 | 0.2308 | 0.2029 | 56.35% |
| Live_60Dates_2025_2026 | M6_SelfLearning_LLM_Compact | 413 | 33.90% | 0.3204 | 0.3440 | 0.4023 | 0.2083 | 0.3505 | 54.24% |
| Test_2026 | M6_SelfLearning_LLM_Compact | 252 | 34.92% | 0.3293 | 0.3593 | 0.4279 | 0.2167 | 0.3432 | 55.95% |

---

## 3. Nghiên cứu Loại bỏ Từng Thành phần
### 3.1. Ablation M1–M5 Toàn kỳ OOS (1.172 phiên, Phí 50 bps)
| strategy | total_return | cagr | sharpe_ratio | sortino_ratio | max_drawdown | excess_return | n_executed_trades | total_costs_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1_BuyHold_7Banks | +45.30% | +8.37% | +0.331 | +0.455 | -41.90% | +27.08% | 7 | 0.20% |
| M2_ML_Logistic_PosFilter | +14.60% | +2.97% | +0.114 | +0.160 | -43.07% | -3.62% | 576 | 47.90% |
| M3_ML_Regime_Hysteresis | +29.87% | +5.78% | +0.245 | +0.349 | -31.14% | +11.65% | 521 | 25.11% |
| M4_MultiAgent_rule | -3.14% | -0.68% | -0.140 | -0.191 | -32.34% | -21.35% | 928 | 29.55% |
| M5_Hybrid_ML_MultiAgent_rule | +50.19% | +9.14% | +0.440 | +0.638 | -30.84% | +31.97% | 540 | 29.88% |

### 3.2. Loại bỏ Từng Tác tử Độc lập (Leave-One-Agent-Out Component Ablation)
| window | variant | ablated_component | total_return | sharpe_ratio | max_drawdown | n_executed_trades | delta_sharpe_vs_full | delta_return_vs_full | delta_maxdd_vs_full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_oos_1172 | Full_M5_Hybrid | None (Full Baseline) | +50.19% | +0.440 | -30.84% | 540 | +0.000 | +0.00% | +0.00% |
| full_oos_1172 | No_TechnicalAgent | TechnicalAgent | +25.31% | +0.196 | -31.43% | 531 | -0.244 | -24.88% | -0.59% |
| full_oos_1172 | No_NewsSentimentAgent | NewsSentimentAgent | +55.68% | +0.486 | -32.66% | 533 | +0.046 | +5.49% | -1.81% |
| full_oos_1172 | No_RegimeExposureCap | RegimeAgent (Exposure Cap) | +45.24% | +0.331 | -44.85% | 535 | -0.110 | -4.95% | -14.01% |
| full_oos_1172 | No_HysteresisTurnoverControl | Hysteresis Allocator | +34.79% | +0.300 | -33.93% | 524 | -0.141 | -15.40% | -3.08% |
| full_oos_1172 | No_MLPrior | ML Logistic Prior | -3.14% | -0.140 | -32.34% | 928 | -0.580 | -53.32% | -1.49% |
| track_b_pit31_414 | TrackB_Full_5Agent_Strict31 | None (Full 5-Agent Strict31) | +11.56% | +0.296 | -23.36% | 219 | +0.000 | +0.00% | +0.00% |
| track_b_pit31_414 | TrackB_No_FundamentalAgent | FundamentalAgent (31Q PIT) | +13.46% | +0.359 | -20.30% | 218 | +0.063 | +1.91% | +3.06% |
| track_b_pit31_414 | TrackB_No_NewsSentimentAgent | NewsSentimentAgent | +10.67% | +0.268 | -23.59% | 221 | -0.027 | -0.89% | -0.23% |
| track_b_pit31_414 | TrackB_No_TechnicalAgent | TechnicalAgent | +26.31% | +0.764 | -18.98% | 216 | +0.469 | +14.75% | +4.37% |
| track_b_pit31_414 | TrackB_No_RegimeExposureCap | RegimeAgent (Exposure Cap) | +10.79% | +0.254 | -33.63% | 217 | -0.041 | -0.77% | -10.27% |

### 3.3. Phân tách Kết quả Đúng chuẩn Đề cương BM02: Tập Kiểm định `Val (2025)` vs Tập Kiểm tra `Test (01–09/2026)`
| split | strategy | n_sessions | total_return | sharpe_ratio | max_drawdown | excess_return | n_executed_trades | accuracy_3class | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Val_2025 | M1_BuyHold_7Banks | 249 | +28.73% | +1.029 | -18.59% | -11.82% | 7 | N/A | N/A |
| Test_2026 | M1_BuyHold_7Banks | 182 | -1.50% | -0.097 | -21.48% | -0.39% | 7 | N/A | N/A |
| Val_2025 | M2_ML_Logistic_PosFilter | 245 | +22.07% | +0.745 | -32.48% | -21.04% | 139 | N/A | N/A |
| Test_2026 | M2_ML_Logistic_PosFilter | 182 | -9.98% | -0.588 | -27.15% | -8.88% | 93 | N/A | N/A |
| Val_2025 | M3_ML_Regime_Hysteresis | 245 | +34.40% | +1.213 | -29.20% | -8.71% | 127 | N/A | N/A |
| Test_2026 | M3_ML_Regime_Hysteresis | 182 | -3.29% | -0.463 | -14.28% | -2.18% | 89 | N/A | N/A |
| Val_2025 | M5_Hybrid_ML_MultiAgent_rule | 245 | +29.35% | +1.064 | -29.20% | -13.76% | 132 | 37.90% | 0.3470 |
| Test_2026 | M5_Hybrid_ML_MultiAgent_rule | 182 | +0.01% | -0.130 | -13.92% | +1.12% | 88 | 43.25% | 0.3637 |
| Val_2025_H2 | M5_llm_v1 | 115 | -11.53% | -0.886 | -30.59% | -29.75% | 75 | 31.06% | 0.3071 |
| Test_2026 | M5_llm_v1 | 182 | -2.63% | -0.348 | -14.50% | -1.52% | 82 | 36.90% | 0.3475 |
| Val_2025_H2 | M5_llm_v2 | 115 | +13.27% | +0.937 | -26.63% | -4.94% | 62 | 32.30% | 0.3154 |
| Test_2026 | M5_llm_v2 | 182 | -7.01% | -0.834 | -15.93% | -5.91% | 102 | 34.52% | 0.3115 |
| Val_2025_H2 | M5_llm_v2_pit31 | 115 | +16.76% | +1.132 | -24.00% | -1.45% | 66 | 32.30% | 0.3224 |
| Test_2026 | M5_llm_v2_pit31 | 182 | -5.61% | -0.745 | -14.84% | -4.50% | 100 | 29.76% | 0.2811 |
| Val_2025_H2 | M6_SelfLearning_LLM_Compact | 115 | +7.69% | +0.576 | -26.25% | -10.52% | 81 | 32.30% | 0.3048 |
| Test_2026 | M6_SelfLearning_LLM_Compact | 182 | -3.08% | -0.430 | -15.97% | -1.98% | 123 | 34.92% | 0.3293 |

---

## 4. Kiểm định Ý nghĩa Thống kê, Độ nhạy Chi phí & Chế độ Thị trường
### 4.1. Newey-West HAC (5 lags) & Block Bootstrap Sharpe vs VN-Index
| strategy | sharpe_strategy | sharpe_vnindex | delta_sharpe_vs_vni | delta_sharpe_ci95_low | delta_sharpe_ci95_high | boot_pvalue_vs_vni | nw_t_stat_vs_vni | nw_pvalue_vs_vni |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1_BuyHold_7Banks | +0.331 | +0.129 | +0.202 | -0.287 | +0.720 | 0.2213 | +0.936 | 0.3491 |
| M2_ML_Logistic_PosFilter | +0.114 | +0.129 | -0.015 | -0.861 | +0.801 | 0.5133 | +0.013 | 0.9892 |
| M3_ML_Regime_Hysteresis | +0.245 | +0.129 | +0.115 | -0.839 | +1.034 | 0.3933 | +0.152 | 0.8788 |
| M5_Hybrid_ML_MultiAgent | +0.440 | +0.129 | +0.311 | -0.660 | +1.251 | 0.2473 | +0.514 | 0.6073 |

### 4.2. Độ nhạy Chi phí Giao dịch (30 / 50 / 80 bps khứ hồi)
| strategy | cost_profile | round_trip_bps | total_return | sharpe_ratio | max_drawdown | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- |
| M1_BuyHold_7Banks | Low_30bps_RT | 30 | +45.45% | +0.332 | -41.90% | 7 |
| M1_BuyHold_7Banks | Base_50bps_RT | 50 | +45.30% | +0.331 | -41.90% | 7 |
| M1_BuyHold_7Banks | High_80bps_RT | 80 | +45.09% | +0.330 | -41.90% | 7 |
| M2_ML_Logistic_PosFilter | Low_30bps_RT | 30 | +38.16% | +0.286 | -41.17% | 576 |
| M2_ML_Logistic_PosFilter | Base_50bps_RT | 50 | +14.60% | +0.114 | -43.07% | 576 |
| M2_ML_Logistic_PosFilter | High_80bps_RT | 80 | -13.41% | -0.143 | -45.95% | 576 |
| M3_ML_Regime_Hysteresis | Low_30bps_RT | 30 | +42.52% | +0.371 | -29.60% | 521 |
| M3_ML_Regime_Hysteresis | Base_50bps_RT | 50 | +29.87% | +0.245 | -31.14% | 521 |
| M3_ML_Regime_Hysteresis | High_80bps_RT | 80 | +12.97% | +0.056 | -33.38% | 521 |
| M5_Hybrid_ML_MultiAgent | Low_30bps_RT | 30 | +66.09% | +0.577 | -29.35% | 540 |
| M5_Hybrid_ML_MultiAgent | Base_50bps_RT | 50 | +50.19% | +0.440 | -30.84% | 540 |
| M5_Hybrid_ML_MultiAgent | High_80bps_RT | 80 | +29.15% | +0.236 | -33.02% | 540 |

### 4.3. Phân rã Hiệu năng theo Chế độ Thị trường (Regime Attribution)
| market_regime | strategy | n_sessions | ann_return | ann_vni_return | ann_active_return | ann_volatility | regime_sharpe | avg_equity_exposure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BULL_CALM | M1_BuyHold_7Banks | 458 | +61.02% | +56.30% | +4.72% | 17.04% | +3.405 | 100.0% |
| BULL_VOLATILE | M1_BuyHold_7Banks | 36 | +21.35% | +19.69% | +1.66% | 28.54% | +0.643 | 100.0% |
| SIDEWAYS | M1_BuyHold_7Banks | 339 | -5.74% | -2.29% | -3.45% | 17.86% | -0.490 | 99.7% |
| BEAR_STRESS | M1_BuyHold_7Banks | 339 | -41.40% | -56.68% | +15.28% | 33.64% | -1.320 | 100.0% |
| BULL_CALM | M2_ML_Logistic_PosFilter | 458 | +56.81% | +56.30% | +0.50% | 18.89% | +2.849 | 78.4% |
| BULL_VOLATILE | M2_ML_Logistic_PosFilter | 36 | -60.95% | +19.69% | -80.63% | 36.30% | -1.761 | 97.2% |
| SIDEWAYS | M2_ML_Logistic_PosFilter | 339 | -13.01% | -2.29% | -10.72% | 19.40% | -0.825 | 79.6% |
| BEAR_STRESS | M2_ML_Logistic_PosFilter | 339 | -37.68% | -56.68% | +19.00% | 29.55% | -1.377 | 68.4% |
| BULL_CALM | M3_ML_Regime_Hysteresis | 458 | +50.13% | +56.30% | -6.17% | 18.15% | +2.596 | 72.2% |
| BULL_VOLATILE | M3_ML_Regime_Hysteresis | 36 | -68.66% | +19.69% | -88.35% | 32.67% | -2.193 | 67.2% |
| SIDEWAYS | M3_ML_Regime_Hysteresis | 339 | -16.59% | -2.29% | -14.30% | 13.15% | -1.490 | 46.1% |
| BEAR_STRESS | M3_ML_Regime_Hysteresis | 339 | -20.08% | -56.68% | +36.60% | 11.04% | -2.091 | 21.9% |
| BULL_CALM | M5_Hybrid_ML_MultiAgent | 458 | +53.78% | +56.30% | -2.52% | 18.23% | +2.786 | 73.3% |
| BULL_VOLATILE | M5_Hybrid_ML_MultiAgent | 36 | -67.06% | +19.69% | -86.75% | 32.57% | -2.151 | 67.2% |
| SIDEWAYS | M5_Hybrid_ML_MultiAgent | 339 | -11.73% | -2.29% | -9.44% | 13.48% | -1.093 | 46.2% |
| BEAR_STRESS | M5_Hybrid_ML_MultiAgent | 339 | -19.17% | -56.68% | +37.51% | 11.07% | -2.003 | 22.5% |

---

## 5. Nghiên cứu Sự kiện (Event Study) & Track B Tích hợp BCTC Point-in-Time
### 5.1. Event Study quanh Ngày Công bố BCTC Chính thức
| event_type | n_events | mean_ar_t0 | mean_car_0_to_5 | mean_car_m3_to_p5 | positive_car_ratio | t_stat | p_value_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OFFICIAL_BCTC_DISCLOSURE | 26 | +0.2448% | +0.1887% | +0.3023% | 50.00% | +0.304 | 0.7638 |

### 5.2. Event Study quanh Tin tức & CBTT Cấu trúc Mức độ Trọng yếu Cao (`high`)
| event_type | n_events | mean_ar_t0 | mean_car_0_to_5 | mean_car_m3_to_p5 | positive_car_ratio | t_stat | p_value_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ALL_HIGH_MATERIALITY | 128 | +0.1225% | +0.0366% | +0.6263% | 53.12% | +1.512 | 0.1329 |
| HIGH_MAT_POSITIVE | 107 | +0.1346% | +0.1416% | +0.5363% | 54.21% | +1.212 | 0.2282 |
| credit_macro_policy | 5 | +0.8385% | +0.5685% | +1.2645% | 60.00% | +0.421 | 0.6954 |
| dividend_capital | 24 | -0.1303% | -0.1359% | +0.6243% | 41.67% | +0.629 | 0.5353 |
| earnings | 16 | +0.2591% | -1.8733% | -1.7665% | 37.50% | -1.839 | 0.0859 |
| governance_management | 49 | -0.0835% | +0.2613% | +0.3642% | 57.14% | +0.618 | 0.5395 |
| market_commentary | 49 | +0.4107% | +0.7075% | +2.1241% | 65.31% | +2.937 | 0.0051 |

### 5.2b. Kiểm định Đưa Kết quả Event Study (`Val 2025`) vào `NewsSentimentAgent` trên `Test 2026`
| variant | n_sessions | n_news_adjusted | total_return | sharpe_ratio | max_drawdown | mean_rank_ic | accuracy_3class | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Test2026_NoEventStudyPrior | 182 | 0 | -5.15% | -0.596 | -14.54% | -0.0734 | 42.46% | 0.3626 |
| Test2026_WithCausalEventStudyPrior | 182 | 184 | -5.15% | -0.596 | -14.54% | -0.0724 | 42.86% | 0.3652 |

### 5.3. Track B — Tích hợp BCTC Chính thức 31 Quý (`2025-02` → `2026-09`)
| strategy | pit_coverage_pct | n_sessions | total_return | cagr | sharpe_ratio | max_drawdown | excess_return | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TrackB_BuyHold_7Banks | 0.00 | 414 | +25.31% | +14.72% | +0.558 | -22.33% | -15.84% | 7 |
| B0_Hybrid_NoFundamental | 0.00 | 414 | +13.46% | +7.99% | +0.359 | -20.30% | -27.68% | 218 |
| B1_Hybrid_StrictOfficialPIT_31Q | 62.31 | 414 | +11.56% | +6.88% | +0.296 | -23.36% | -29.59% | 219 |
| B2_Hybrid_StatutorySensitivity_56Q | 97.93 | 414 | +10.61% | +6.33% | +0.265 | -23.93% | -30.53% | 223 |

---

## 6. Đánh giá Live LLM Multi-Agent (60 phiên tái cân bằng, `2025-07-22` → `2026-09-29`)
### 6.1. Chất lượng Tín hiệu & Xếp hạng Chéo (`v1` → `v2` → `v2_pit31`)
| variant | n_dates | mean_rank_ic | rank_ic_hit_rate | top2_excess_fwd5 | tech_score_rank_ic | corr_tech_mom5 | corr_judge_ml | judge_score_mean | nonzero_news_count | verified_fund_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_rule | 59 | -0.0593 | 45.76% | -0.1169% | -0.0200 | -0.179 | +0.992 | -0.087 | 70 | 0 |
| M5_llm_v1 | 59 | -0.1021 | 38.98% | -0.2855% | -0.0785 | +0.308 | +0.828 | -0.121 | 158 | 0 |
| M5_llm_v2 | 59 | -0.0419 | 45.76% | -0.0023% | +0.0687 | -0.488 | +0.947 | -0.074 | 107 | 0 |
| M5_llm_v2_pit31 | 59 | -0.0344 | 47.46% | +0.1013% | +0.0687 | -0.488 | +0.943 | -0.038 | 107 | 316 |

### 6.2. Đối chiếu Backtest Đồng chuẩn (`top_k=2` và `top_k=3` trên cùng 297 phiên)
| top_k | variant | total_return | cagr | sharpe_ratio | max_drawdown | n_executed_trades | total_costs_pct | avg_target_exposure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | M5_rule | +10.89% | +9.16% | +0.363 | -30.88% | 118 | 8.18% | 55.1% |
| 2 | M5_llm_v1 | -7.27% | -6.20% | -0.310 | -31.82% | 125 | 9.41% | 57.2% |
| 2 | M5_llm_v2 | -2.44% | -2.08% | -0.104 | -35.78% | 125 | 8.31% | 58.0% |
| 2 | M5_llm_v2_pit31 | +3.56% | +3.01% | +0.114 | -32.34% | 130 | 8.27% | 53.4% |
| 3 | M5_rule | +9.63% | +8.12% | +0.325 | -30.84% | 153 | 8.70% | 55.1% |
| 3 | M5_llm_v1 | -14.24% | -12.22% | -0.627 | -35.86% | 158 | 9.42% | 58.8% |
| 3 | M5_llm_v2 | +4.76% | +4.02% | +0.154 | -31.04% | 165 | 9.23% | 58.0% |
| 3 | M5_llm_v2_pit31 | +9.84% | +8.29% | +0.333 | -27.85% | 166 | 8.85% | 56.8% |

### 6.3. Bảng Strategy Đầy đủ — Bản `v2_pit31` (Đủ 5 Agent: Tech + PIT Fund 31Q + PIT News + Regime + Judge, `anonymize=True`)
| strategy | total_return | cagr | sharpe_ratio | max_drawdown | excess_return | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- |
| M1_BuyHold_7Banks | +6.38% | +5.39% | +0.215 | -21.65% | -10.78% | 7 |
| M2_ML_Logistic_PosFilter | -9.61% | -8.22% | -0.243 | -43.07% | -26.78% | 162 |
| M3_ML_Regime_Hysteresis | +3.76% | +3.18% | +0.118 | -31.14% | -13.41% | 153 |
| M4_MultiAgent_rule | +0.87% | +0.74% | +0.002 | -29.46% | -16.29% | 234 |
| M5_Hybrid_ML_MultiAgent_rule | +3.97% | +3.36% | +0.128 | -31.34% | -13.19% | 164 |
| M4_MultiAgent_llm | -6.22% | -5.30% | -0.371 | -21.30% | -23.38% | 243 |
| M5_Hybrid_ML_MultiAgent_llm | +9.84% | +8.29% | +0.333 | -27.85% | -7.33% | 166 |

### 6.3. Bảng Strategy Đầy đủ — Bản `v2` (Tech + PIT News + Regime + Judge, `anonymize=True`)
| strategy | total_return | cagr | sharpe_ratio | max_drawdown | excess_return | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- |
| M1_BuyHold_7Banks | +6.38% | +5.39% | +0.215 | -21.65% | -10.78% | 7 |
| M2_ML_Logistic_PosFilter | -9.61% | -8.22% | -0.243 | -43.07% | -26.78% | 162 |
| M3_ML_Regime_Hysteresis | +3.76% | +3.18% | +0.118 | -31.14% | -13.41% | 153 |
| M4_MultiAgent_rule | -3.73% | -3.17% | -0.182 | -32.34% | -20.89% | 237 |
| M5_Hybrid_ML_MultiAgent_rule | +9.63% | +8.12% | +0.325 | -30.84% | -7.53% | 153 |
| M4_MultiAgent_llm | -0.72% | -0.61% | -0.100 | -19.88% | -17.88% | 255 |
| M5_Hybrid_ML_MultiAgent_llm | +4.76% | +4.02% | +0.154 | -31.04% | -12.41% | 165 |

### 6.4. Bot Tự học Nhân quả & Tối ưu Hóa Token (`M6 Self-Learning` vs `v1` / `v2` / `v2_pit31`)
| variant | api_calls | total_tokens | tokens_per_date | token_savings_vs_v2_pit31_pct | est_cost_vnd | n_real_ticker_leaks | mean_rank_ic | top2_excess_fwd5 | total_return | sharpe_ratio | max_drawdown | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_rule | 0 | 0 | 0.0 | +100.00 | 0 | 0 | -0.0593 | -0.1200% | +9.63% | +0.325 | -30.84% | 153 |
| M5_llm_v1 | 180 | 601762 | 10,029.4 | +14.65 | 2,833 | 44 | -0.1021 | -0.2900% | -14.24% | -0.627 | -35.86% | 158 |
| M5_llm_v2 | 180 | 591817 | 9,863.6 | +16.06 | 2,732 | 0 | -0.0419 | -0.0000% | +4.76% | +0.154 | -31.04% | 165 |
| M5_llm_v2_pit31 | 211 | 705089 | 11,751.5 | +0.00 | 3,318 | 0 | -0.0344 | +0.1000% | +9.84% | +0.333 | -27.85% | 166 |
| M5_SelfLearning_OnlineHedge_0Tok | 0 | 0 | 0.0 | +100.00 | 0 | 0 | -0.0369 | +0.0700% | +18.90% | +0.641 | -24.05% | 160 |
| M6_SelfLearning_LLM_Compact | 66 | 57714 | 961.9 | +91.81 | 287 | 0 | -0.0146 | +0.0200% | +4.35% | +0.141 | -28.69% | 205 |

### 6.5. So sánh Kiến trúc Đa tác tử: Hội đồng 1 Vòng (Single-Pass) vs Tranh biện Đa vòng Phản biện + Tác tử Phủ quyết Rủi ro (`M7 Debate & Risk Veto`)
#### 6.5a. Ablation Kiến trúc Toàn kỳ OOS (1.172 phiên, 0 Token — Tách riêng tác động của Debate vs Risk Veto)
| variant | architecture | n_rounds | veto_enabled | veto_rate_pct | hard_veto_rate_pct | mean_rank_ic | total_return | sharpe_ratio | sortino_ratio | max_drawdown | n_executed_trades | total_costs_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_SinglePass_rule | Single-Pass Council | 0 | False | 0.00 | 0.00 | +0.0116 | +43.49% | +0.377 | +0.543 | -31.34% | 549 | 29.61% |
| M7_Debate_R1_NoVeto_rule | Multi-Agent Debate (No Veto) | 1 | False | 0.00 | 0.00 | +0.0107 | +18.53% | +0.121 | +0.172 | -33.00% | 552 | 27.15% |
| M7_Debate_R1_Veto_rule | Debate + Risk Veto | 1 | True | 6.50 | 2.49 | +0.0148 | +10.15% | +0.012 | +0.017 | -29.19% | 544 | 25.83% |
| M7_Debate_R2_Veto_rule | Debate R2 + Risk Veto | 2 | True | 6.38 | 2.37 | +0.0139 | +10.11% | +0.012 | +0.016 | -29.22% | 542 | 25.81% |

#### 6.5b. Đối chiếu Single-Pass (`M5`/`M6`) vs Tranh biện Đa vòng + Veto (`M7`) trên Cửa sổ 60 kỳ OOS (Hiệu quả vs Chi phí Token)
| variant | n_rounds | veto_enabled | veto_rate_pct | api_calls | total_tokens | tokens_per_date | est_cost_vnd | n_real_ticker_leaks | mean_rank_ic | total_return | sharpe_ratio | max_drawdown | n_executed_trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_SinglePass_rule | 0 | False | 0.00 | 0 | 0 | 0.0 | 0 | 0 | -0.0702 | +3.97% | +0.128 | -31.34% | 164 |
| M5_SinglePass_LLM_v2_pit31 | 0 | False | 0.00 | 211 | 705089 | 11,751.5 | 3,318 | 0 | -0.0344 | +9.84% | +0.333 | -27.85% | 166 |
| M6_SelfLearning_LLM_Compact | 0 | False | 0.00 | 66 | 57714 | 961.9 | 287 | 0 | -0.0146 | +4.35% | +0.141 | -28.69% | 205 |
| M5_SelfLearning_OnlineHedge_0Tok | 0 | False | 0.00 | 0 | 0 | 0.0 | 0 | 0 | -0.0369 | +18.90% | +0.641 | -24.05% | 160 |
| M7_Debate_R1_NoVeto_rule | 1 | False | 0.00 | 0 | 0 | 0.0 | 0 | 0 | -0.0720 | +1.51% | +0.041 | -33.00% | 169 |
| M7_Debate_R1_Veto_rule | 1 | True | 7.38 | 0 | 0 | 0.0 | 0 | 0 | -0.0751 | -1.21% | -0.099 | -29.19% | 165 |
| M7_Debate_R2_Veto_rule | 2 | True | 7.14 | 0 | 0 | 0.0 | 0 | 0 | -0.0775 | -1.25% | -0.101 | -29.22% | 166 |
| M7_Debate_R1_NoVeto_LLM | 1 | False | 0.00 | 180 | 182729 | 3,045.5 | 970 | 0 | -0.0856 | -13.87% | -0.621 | -36.75% | 196 |
| M7_Debate_R1_Veto_LLM | 1 | True | 13.81 | 180 | 182729 | 3,045.5 | 970 | 0 | -0.0634 | -12.24% | -0.656 | -32.46% | 188 |
| M7_Debate_R2_NoVeto_LLM | 2 | False | 0.00 | 300 | 305158 | 5,086.0 | 1,622 | 0 | -0.0734 | -9.48% | -0.436 | -34.47% | 180 |
| M7_Debate_R2_Veto_LLM | 2 | True | 57.14 | 360 | 366189 | 6,103.1 | 1,947 | 0 | -0.0567 | -10.15% | -0.752 | -27.20% | 155 |

- **Đánh đổi Kiến trúc (Architecture vs Token Cost):** Mỗi vòng tranh biện phản biện (`BullAgent` vs `BearAgent`) làm tăng số lần gọi LLM từ `1–3.5 calls/phiên` (Single-Pass `M6`/`M5`) lên `3 calls/phiên` (Debate 1 vòng + Deterministic Veto) và `6 calls/phiên` (Debate 2 vòng + LLM Risk Officer), giúp định lượng rõ ràng hiệu quả biên của việc thêm phản biện đa vòng so với chi phí token.
- **Vai trò Tác tử Phủ quyết Rủi ro (`RiskComplianceVetoAgent`):** Lớp kiểm duyệt độc lập sau Judge chặn các quyết định mua đuổi quá mua (`RSI >= 72, z5 >= 1.1`) hoặc mua trong chế độ `BEAR_STRESS`, qua đó kiểm soát rủi ro sụt giảm danh mục mà vẫn giữ nguyên `0` ca rò rỉ mã cổ phiếu thật (`BANK_1..BANK_7`).

---

## 7. Kiểm định Hạn chế LLM, Rò rỉ Dữ liệu, Chi phí & Hướng phát triển (Mục 6 Đề cương BM02)
### 7.1. Kiểm định Định lượng Hallucination, Rò rỉ Mã cổ phiếu, Tuân thủ Schema & Chi phí API
| variant | model | anonymized | n_snapshots | schema_compliance_pct | n_real_ticker_leaks | n_no_news_hallucinations | verified_pit_fund_pct | action_score_consistency_pct | est_cost_vnd_ref | pct_of_bm02_budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_llm_v1 | gemini-3.1-flash-lite | False | 420 | 100.00 | 44 | 0 | 0.00 | 98.10 | 2,833 | 0.1090 |
| M5_llm_v2 | gemini-3.1-flash-lite | True | 420 | 100.00 | 0 | 0 | 0.00 | 95.71 | 2,732 | 0.1051 |
| M5_llm_v2_pit31 | gemini-3.1-flash-lite | True | 420 | 100.00 | 0 | 0 | 75.24 | 95.95 | 3,318 | 0.1276 |
| Local_Qwen25_3B_SingleStock_7Banks | qwen2.5:3b | False | 7 | 100.00 | 7 | 2 | 100.00 | N/A | 0 | 0.0000 |

### 7.2. Tổng kết Hạn chế Thực nghiệm & Hướng Mở rộng
1. **Giới hạn lịch sử BCTC (8 quý `2024-Q4..2026-Q3`):** Chỉ 31/56 quý có ngày công bố sơ cấp xác minh từ IR/HOSE; chưa đủ chiều dài lịch sử 2020–2024 để huấn luyện ML cơ bản dài hạn.
2. **Ý nghĩa thống kê:** Mặc dù `M5_Hybrid_ML_MultiAgent_rule` đạt Sharpe cao hơn VN-Index trên 1.172 phiên OOS và kiểm soát drawdown hiệu quả trong `BEAR_STRESS`, chênh lệch Sharpe chưa đạt ngưỡng ý nghĩa thống kê 5% (`p > 0.05`) do cỡ mẫu 5 năm và tương quan nội ngành ngân hàng cao.
3. **Vai trò thực chứng của LLM (`v1` → `v2` → `v2_pit31`):** LLM thuần (`M4_llm`, không có ML prior) vẫn kém ổn định trên 60 kỳ tái cân bằng. Tuy nhiên khi nâng cấp `v2` (z-score chéo chống FOMO + tin tức cấu trúc PIT + ẩn danh `BANK_1..BANK_7` đạt `0` ca rò rỉ mã) và tích hợp đủ BCTC PIT 31 quý (`v2_pit31`), mô hình kết hợp `M5_Hybrid_ML_MultiAgent_llm` cải thiện rõ rệt cả `techRankIC` lẫn hiệu quả danh mục OOS với chi phí API rất thấp (~0.11–0.13% dự toán BM02 cho 60 kỳ tái cân bằng), trong khi mô hình cục bộ 3B (`qwen2.5:3b`) cho thấy tỷ lệ ảo giác số học cao hơn ở các chỉ báo kỹ thuật đơn lẻ.

---

## 8. Kiểm định Thực thi Sổ lệnh HOSE (Limit Order Book) & Mô phỏng Microstructure Bot
### 8.1. Kiểm định Sức chịu tải Vốn & Tác động Thị trường trên Sổ lệnh HOSE Thực (`1B → 50B VND`)
| strategy | engine | initial_capital_bn_vnd | total_return | sharpe_ratio | max_drawdown | fill_rate_pct | eff_lob_slippage_bps | partial_or_unfilled_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_rule_full1172 | Flat_5bps_Baseline | 1.0 | +50.19% | +0.440 | -30.84% | 100.00 | 5.00 | 0.00 |
| M5_rule_full1172 | HOSE_LOB_Engine | 1.0 | +35.46% | +0.302 | -31.40% | 100.00 | 16.15 | 0.00 |
| M5_rule_full1172 | HOSE_LOB_Engine | 5.0 | +19.26% | +0.129 | -31.86% | 99.60 | 26.02 | 0.37 |
| M5_rule_full1172 | HOSE_LOB_Engine | 20.0 | -7.80% | -0.221 | -33.11% | 88.40 | 45.27 | 14.66 |
| M5_rule_full1172 | HOSE_LOB_Engine | 50.0 | -16.69% | -0.387 | -33.59% | 66.48 | 56.84 | 35.66 |
| M5_llm_v2_pit31_60d | Flat_5bps_Baseline | 1.0 | +9.84% | +0.333 | -27.85% | 100.00 | 5.00 | 0.00 |
| M5_llm_v2_pit31_60d | HOSE_LOB_Engine | 1.0 | +7.49% | +0.252 | -28.74% | 100.00 | 12.67 | 0.00 |
| M5_llm_v2_pit31_60d | HOSE_LOB_Engine | 5.0 | +6.63% | +0.221 | -29.11% | 100.00 | 14.65 | 0.00 |
| M5_llm_v2_pit31_60d | HOSE_LOB_Engine | 20.0 | +3.65% | +0.113 | -29.84% | 98.75 | 28.07 | 0.60 |
| M5_llm_v2_pit31_60d | HOSE_LOB_Engine | 50.0 | +2.55% | +0.069 | -30.44% | 90.01 | 40.34 | 8.93 |

### 8.2. Thực nghiệm Phụ trợ: Bot Giao dịch Sổ lệnh Microstructure (Độ chính xác vs Lợi nhuận Ròng Sau Spread/Phí)
| bot_strategy | oos_steps | all_step_accuracy_pct | triggered_accuracy_pct | n_trades | ending_inventory_shares | total_fees_vnd | net_pnl_vnd | max_pnl_drawdown_vnd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_Random_Bot | 1199 | 47.21 | 47.21 | 1117 | 300 | 10,369,125 | -31,294,125 | -31,352,425 |
| LOB_Logistic_Raw_p50 | 1199 | 59.38 | 59.38 | 893 | -100 | 8,297,070 | -19,372,070 | -19,408,610 |
| LOB_Logistic_ConfFilter_p58 | 1199 | 59.38 | 64.40 | 430 | -400 | 3,996,585 | -8,726,585 | -8,726,585 |
| LOB_SmallMLP_Raw_p50 | 1199 | 61.38 | 61.38 | 853 | -100 | 7,926,420 | -18,981,420 | -19,017,960 |
| LOB_SmallMLP_ConfFilter_p58 | 1199 | 61.38 | 64.82 | 382 | -400 | 3,542,820 | -7,122,820 | -7,135,045 |

### 8.3. Đánh giá Tài khoản Giả lập 500 Triệu VND & Hiệu quả Training
| account | ending_nav_vnd | net_profit_vnd | total_return_pct | sharpe_ratio | max_drawdown_pct | closed_sell_win_rate_pct | profit_factor | alpha_vs_untrained_vnd | gain_vs_llm_v1_vnd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Acc0_BuyHold_7Banks | 531,740,135 | +31,740,135 | +6.35 | +0.213 | -21.34 | 0.00 | 0.00 | +107,267,465 | +112,616,322 |
| Acc1_Untrained_Random_Bot | 424,472,670 | -75,527,330 | -15.11 | -0.846 | -24.79 | 39.34 | 0.76 | +0 | +5,348,858 |
| Acc2_PreUpgrade_LLM_v1 | 419,123,812 | -80,876,188 | -16.18 | -0.729 | -36.31 | 40.28 | 0.73 | -5,348,858 | +0 |
| Acc3_Trained_5Agent_LLM_v2_pit31 | 537,348,230 | +37,348,230 | +7.47 | +0.251 | -28.69 | 32.10 | 1.23 | +112,875,560 | +118,224,418 |
| Acc4_SelfLearning_Bot_M6 | 510,784,288 | +10,784,288 | +2.16 | +0.060 | -29.42 | 45.10 | 1.11 | +86,311,618 | +91,660,475 |

### 8.4. Nghiên cứu Tối ưu P0 (Volatility Targeting & Kiểm soát Turnover — Hiệu chỉnh chặt trên `<= 2025-12-31`)
#### Hiệu chỉnh trên tập Pre-2026 (`2022-01-13` → `2025-12-31`, không nhìn trước `Test 2026`)
| profile | total_return | sharpe_ratio | max_drawdown | calmar_ratio | n_executed_trades | total_costs_pct | selected_for_oos |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_BM02 | +50.70% | +0.541 | -29.20% | 0.377 | 452 | 22.86% | False |
| P0_LowBV40_Cap | +47.50% | +0.512 | -29.01% | 0.358 | 452 | 22.35% | False |
| P0_VolTarget16 | +38.67% | +0.446 | -25.88% | 0.335 | 452 | 20.86% | False |
| P0_Turnover_SM32_NTB05 | +41.33% | +0.440 | -29.20% | 0.315 | 447 | 21.53% | False |
| P0_Stride2_RegimeAware | +60.34% | +0.637 | -22.69% | 0.563 | 429 | 15.69% | True |
| P0_Combined_VolTarget_Turnover | +51.65% | +0.602 | -21.39% | 0.523 | 424 | 14.52% | False |

#### Kiểm chứng Khóa Tham số Ngoài Mẫu (`Baseline_BM02` vs `Selected P0`)
| model | window | profile | total_return | sharpe_ratio | max_drawdown | n_executed_trades | total_costs_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M5_rule | Full_OOS_1172 | Baseline_BM02 | +50.19% | +0.440 | -30.84% | 540 | 29.88% |
| M5_rule | Pre2026_Calib | Baseline_BM02 | +50.70% | +0.541 | -29.20% | 452 | 22.86% |
| M5_rule | Test_2026_Unseen | Baseline_BM02 | +0.01% | -0.130 | -13.92% | 88 | 4.81% |
| M5_llm_v2_pit31 | Live_60Dates | Baseline_BM02 | +9.84% | +0.333 | -27.85% | 166 | 8.85% |
| M5_llm_v2_pit31 | Test_2026_Unseen | Baseline_BM02 | -5.61% | -0.745 | -14.84% | 100 | 4.30% |
| M5_OnlineHedge_0Tok | Live_60Dates | Baseline_BM02 | +18.90% | +0.641 | -24.05% | 160 | 9.28% |
| M5_OnlineHedge_0Tok | Test_2026_Unseen | Baseline_BM02 | +3.12% | +0.159 | -10.28% | 91 | 4.96% |
| M6_SelfLearning_LLM_Compact | Live_60Dates | Baseline_BM02 | +4.35% | +0.141 | -28.69% | 205 | 9.87% |
| M6_SelfLearning_LLM_Compact | Test_2026_Unseen | Baseline_BM02 | -3.08% | -0.430 | -15.97% | 123 | 4.58% |
| M5_rule | Full_OOS_1172 | P0_Stride2_RegimeAware | +46.96% | +0.413 | -25.76% | 506 | 20.13% |
| M5_rule | Pre2026_Calib | P0_Stride2_RegimeAware | +60.34% | +0.637 | -22.69% | 429 | 15.69% |
| M5_rule | Test_2026_Unseen | P0_Stride2_RegimeAware | -8.03% | -1.034 | -14.27% | 77 | 2.91% |
| M5_llm_v2_pit31 | Live_60Dates | P0_Stride2_RegimeAware | -1.09% | -0.100 | -27.60% | 162 | 5.75% |
| M5_llm_v2_pit31 | Test_2026_Unseen | P0_Stride2_RegimeAware | +1.34% | -0.002 | -11.76% | 100 | 3.46% |
| M5_OnlineHedge_0Tok | Live_60Dates | P0_Stride2_RegimeAware | +24.27% | +0.828 | -19.72% | 152 | 7.40% |
| M5_OnlineHedge_0Tok | Test_2026_Unseen | P0_Stride2_RegimeAware | +6.43% | +0.469 | -10.12% | 85 | 3.71% |
| M6_SelfLearning_LLM_Compact | Live_60Dates | P0_Stride2_RegimeAware | -1.89% | -0.121 | -24.23% | 200 | 7.38% |
| M6_SelfLearning_LLM_Compact | Test_2026_Unseen | P0_Stride2_RegimeAware | -1.99% | -0.325 | -17.01% | 123 | 4.16% |

#### Tác động trên Tài khoản Giả lập Sổ lệnh HOSE 500 Triệu VND (Trước vs Sau P0)
| signal_source | profile | ending_nav_vnd | total_return_pct | sharpe_ratio | max_drawdown_pct | n_trades | total_fees_vnd | closed_sell_win_rate_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5_llm_v2_pit31 | Baseline_BM02 | 537,348,230 | +7.47 | +0.251 | -28.69 | 155 | 34,531,770 | 32.10 |
| M5_llm_v2_pit31 | P0_Turnover_SM32_NTB05 | 537,426,012 | +7.49 | +0.252 | -28.68 | 153 | 34,148,988 | 32.91 |
| M5_llm_v2_pit31 | P0_Stride2_RegimeAware | 487,591,415 | -2.48 | -0.164 | -28.06 | 144 | 22,608,585 | 41.56 |
| M5_OnlineHedge_0Tok | Baseline_BM02 | 581,246,175 | +16.25 | +0.557 | -24.28 | 152 | 36,288,825 | 48.15 |
| M5_OnlineHedge_0Tok | P0_Turnover_SM32_NTB05 | 594,497,200 | +18.90 | +0.646 | -22.42 | 152 | 36,487,800 | 50.00 |
| M5_OnlineHedge_0Tok | P0_Stride2_RegimeAware | 610,838,262 | +22.17 | +0.765 | -19.85 | 142 | 29,106,738 | 47.95 |
| M6_SelfLearning_LLM_Compact | Baseline_BM02 | 510,784,288 | +2.16 | +0.060 | -29.42 | 192 | 38,500,712 | 45.10 |
| M6_SelfLearning_LLM_Compact | P0_Turnover_SM32_NTB05 | 527,157,562 | +5.43 | +0.178 | -27.12 | 181 | 38,262,438 | 42.27 |
| M6_SelfLearning_LLM_Compact | P0_Stride2_RegimeAware | 482,758,295 | -3.45 | -0.192 | -24.88 | 178 | 28,881,705 | 45.65 |

---

## 9. Phụ lục — Danh mục Bảng biểu & Biểu đồ Đã kiểm chứng
- **Bảng kết quả (`outputs/tables/`):** `agent_component_ablation.csv`, `bm02_3class_classification_metrics.csv`, `bm02_event_study_integration_ablation.csv`, `bm02_val2025_vs_test2026_split.csv`, `cost_sensitivity_summary.csv`, `debate_veto_architecture_benchmark.csv`, `debate_veto_full_oos_ablation.csv`, `event_study_bctc_disclosures.csv`, `event_study_structured_news_events.csv`, `event_study_structured_news_summary.csv`, `event_study_summary.csv`, `hose_lob_execution_stress_test.csv`, `live_llm_topk_apples_to_apples.csv`, `live_llm_vs_rule_rank_diagnostics.csv`, `llm_limitations_audit.csv`, `lob_microstructure_bot_benchmark.csv`, `multi_agent_ablation_metrics.csv`, `multi_agent_decisions_m5.csv`, `multi_agent_decisions_m5_llm.csv`, `multi_agent_decisions_m5_llm_v2.csv`, `multi_agent_decisions_m5_llm_v2_pit31.csv`, `multi_agent_decisions_m6_self_learning.csv`, `multi_agent_decisions_m7_debate_r1_llm.csv`, `multi_agent_decisions_m7_debate_r2_llm.csv`, `multi_agent_live_llm_benchmark.csv`, `multi_agent_live_llm_v2_benchmark.csv`, `multi_agent_live_llm_v2_pit31_benchmark.csv`, `p0_calibration_pre2026.csv`, `p0_oos_validation_comparison.csv`, `p0_paper_trading_500m_before_after.csv`, `p0_regime_attribution_before_after.csv`, `regime_attribution_summary.csv`, `self_learning_token_efficiency_benchmark.csv`, `self_learning_weight_evolution.csv`, `statistical_significance_summary.csv`, `topk_sensitivity_summary.csv`, `track_a_baseline_metrics.csv`, `track_a_fold_summary.csv`, `track_b_fundamental_ablation.csv`
- **Biểu đồ nghiên cứu (`outputs/figures/`):** `agent_component_ablation.png`, `debate_veto_comparison.png`, `event_study_car.png`, `hose_lob_execution_demo.png`, `lob_microstructure_bot_demo.png`, `multi_agent_ablation_curves.png`, `multi_agent_live_llm_curves.png`, `multi_agent_live_llm_v2_curves.png`, `multi_agent_live_llm_v2_pit31_curves.png`, `news_coverage_heatmap.png`, `news_research_coverage_heatmap.png`, `p0_optimization_before_after.png`, `paper_trading_500m_dashboard.png`, `self_learning_bot_analysis.png`, `track_a_drawdowns.png`, `track_a_equity_curves.png`