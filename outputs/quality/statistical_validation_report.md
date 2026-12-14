# Econometric Validation, Regime Attribution & Cost Sensitivity Report

## 1. Newey-West HAC (5 lags) & Block Bootstrap Sharpe Tests
```text
                strategy  n_sessions  sharpe_strategy  sharpe_vnindex  delta_sharpe_vs_vni  delta_sharpe_ci95_low  delta_sharpe_ci95_high  boot_pvalue_vs_vni  ann_active_ret_vs_vni  nw_t_stat_vs_vni  nw_pvalue_vs_vni  ann_active_ret_vs_buyhold  nw_t_stat_vs_buyhold
       M1_BuyHold_7Banks        1172         0.331298        0.129454             0.201844              -0.287405                0.720415            0.221333               0.053157          0.936386          0.349074                   0.000000              0.000000
M2_ML_Logistic_PosFilter        1172         0.063804        0.129454            -0.065650              -0.926304                0.776758            0.570667              -0.010246         -0.112681          0.910283                  -0.063402             -0.812631
 M3_ML_Regime_Hysteresis        1172         0.218442        0.129454             0.088988              -0.870955                1.051138            0.418000               0.010053          0.112707          0.910263                  -0.043103             -0.505176
 M5_Hybrid_ML_MultiAgent        1172         0.400393        0.129454             0.270939              -0.719909                1.227381            0.288667               0.041080          0.454626          0.649379                  -0.012076             -0.143729
```

## 2. Four-State VN-Index Regime Attribution
```text
                strategy market_regime  n_sessions  session_share  ann_return  ann_vni_return  ann_active_return  ann_volatility  regime_sharpe  avg_equity_exposure
       M1_BuyHold_7Banks     BULL_CALM         458       0.390785    0.610213        0.563031           0.047182        0.170376       3.405488             1.000000
       M1_BuyHold_7Banks BULL_VOLATILE          36       0.030717    0.213489        0.196878           0.016611        0.285392       0.642935             1.000000
       M1_BuyHold_7Banks      SIDEWAYS         339       0.289249   -0.057441       -0.022906          -0.034535        0.178597      -0.489600             0.997050
       M1_BuyHold_7Banks   BEAR_STRESS         339       0.289249   -0.413984       -0.566786           0.152801        0.336411      -1.319769             1.000000
M2_ML_Logistic_PosFilter     BULL_CALM         458       0.390785    0.600952        0.563031           0.037921        0.198459       2.876924             0.783843
M2_ML_Logistic_PosFilter BULL_VOLATILE          36       0.030717   -0.577853        0.196878          -0.774731        0.378869      -1.604387             0.972222
M2_ML_Logistic_PosFilter      SIDEWAYS         339       0.289249   -0.114385       -0.022906          -0.091480        0.198931      -0.725806             0.796460
M2_ML_Logistic_PosFilter   BEAR_STRESS         339       0.289249   -0.479688       -0.566786           0.087097        0.295655      -1.723931             0.684366
 M3_ML_Regime_Hysteresis     BULL_CALM         458       0.390785    0.505250        0.563031          -0.057781        0.188966       2.515010             0.722131
 M3_ML_Regime_Hysteresis BULL_VOLATILE          36       0.030717   -0.829913        0.196878          -1.026791        0.339078      -2.536030             0.671995
 M3_ML_Regime_Hysteresis      SIDEWAYS         339       0.289249   -0.153807       -0.022906          -0.130901        0.133986      -1.371841             0.460532
 M3_ML_Regime_Hysteresis   BEAR_STRESS         339       0.289249   -0.214024       -0.566786           0.352762        0.108525      -2.248552             0.218635
 M5_Hybrid_ML_MultiAgent     BULL_CALM         458       0.390785    0.541150        0.563031          -0.021881        0.194045       2.634181             0.733135
 M5_Hybrid_ML_MultiAgent BULL_VOLATILE          36       0.030717   -0.847443        0.196878          -1.044321        0.338862      -2.589378             0.672089
 M5_Hybrid_ML_MultiAgent      SIDEWAYS         339       0.289249   -0.099438       -0.022906          -0.076532        0.138199      -0.936605             0.461483
 M5_Hybrid_ML_MultiAgent   BEAR_STRESS         339       0.289249   -0.207767       -0.566786           0.359019        0.109308      -2.175194             0.225430
```

## 3. HOSE Transaction-Cost & Slippage Sensitivity Grid (30 / 50 / 80 bps RT)
```text
                strategy  cost_profile  round_trip_bps  total_return      cagr  sharpe_ratio  max_drawdown  calmar_ratio  total_costs_pct  n_executed_trades
       M1_BuyHold_7Banks  Low_30bps_RT            30.0      0.454493  0.083891      0.332202     -0.418957      0.200239         0.000999                  7
       M1_BuyHold_7Banks Base_50bps_RT            50.0      0.453041  0.083659      0.331298     -0.418957      0.199683         0.001996                  7
       M1_BuyHold_7Banks High_80bps_RT            80.0      0.450869  0.083310      0.329944     -0.418957      0.198851         0.003488                  7
M2_ML_Logistic_PosFilter  Low_30bps_RT            30.0      0.315217  0.060685      0.240733     -0.404098      0.150174         0.313539                468
M2_ML_Logistic_PosFilter Base_50bps_RT            50.0      0.080274  0.016741      0.063804     -0.424635      0.039424         0.469527                468
M2_ML_Logistic_PosFilter High_80bps_RT            80.0     -0.195725 -0.045754     -0.199998     -0.455623     -0.100421         0.643506                468
 M3_ML_Regime_Hysteresis  Low_30bps_RT            30.0      0.399859  0.075005      0.341924     -0.293661      0.255415         0.157095                413
 M3_ML_Regime_Hysteresis Base_50bps_RT            50.0      0.275351  0.053688      0.218442     -0.309229      0.173620         0.248670                413
 M3_ML_Regime_Hysteresis High_80bps_RT            80.0      0.109047  0.022504      0.034460     -0.331945      0.067794         0.368847                413
 M5_Hybrid_ML_MultiAgent  Low_30bps_RT            30.0      0.623317  0.109789      0.530083     -0.296199      0.370659         0.182151                420
 M5_Hybrid_ML_MultiAgent Base_50bps_RT            50.0      0.469371  0.086266      0.400393     -0.311364      0.277058         0.286931                420
 M5_Hybrid_ML_MultiAgent High_80bps_RT            80.0      0.265391  0.051914      0.206947     -0.333508      0.155659         0.422651                420
```