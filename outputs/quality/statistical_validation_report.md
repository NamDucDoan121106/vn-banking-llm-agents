# Econometric Validation, Regime Attribution & Cost Sensitivity Report

## 1. Newey-West HAC (5 lags) & Block Bootstrap Sharpe Tests
```text
                strategy  n_sessions  sharpe_strategy  sharpe_vnindex  delta_sharpe_vs_vni  delta_sharpe_ci95_low  delta_sharpe_ci95_high  boot_pvalue_vs_vni  ann_active_ret_vs_vni  nw_t_stat_vs_vni  nw_pvalue_vs_vni  ann_active_ret_vs_buyhold  nw_t_stat_vs_buyhold
       M1_BuyHold_7Banks        1172         0.331298        0.129454             0.201844              -0.287405                0.720415            0.221333               0.053157          0.936386          0.349074                   0.000000              0.000000
M2_ML_Logistic_PosFilter        1172         0.114076        0.129454            -0.015378              -0.860991                0.801198            0.513333               0.001162          0.013485          0.989241                  -0.051995             -0.702205
 M3_ML_Regime_Hysteresis        1172         0.244739        0.129454             0.115285              -0.839499                1.033955            0.393333               0.013241          0.152448          0.878834                  -0.039916             -0.477307
 M5_Hybrid_ML_MultiAgent        1172         0.476732        0.129454             0.347278              -0.601284                1.278125            0.226667               0.051004          0.582535          0.560207                  -0.002153             -0.026261
```

## 2. Four-State VN-Index Regime Attribution
```text
                strategy market_regime  n_sessions  session_share  ann_return  ann_vni_return  ann_active_return  ann_volatility  regime_sharpe  avg_equity_exposure
       M1_BuyHold_7Banks     BULL_CALM         458       0.390785    0.610213        0.563031           0.047182        0.170376       3.405488             1.000000
       M1_BuyHold_7Banks BULL_VOLATILE          36       0.030717    0.213489        0.196878           0.016611        0.285392       0.642935             1.000000
       M1_BuyHold_7Banks      SIDEWAYS         339       0.289249   -0.057441       -0.022906          -0.034535        0.178597      -0.489600             0.997050
       M1_BuyHold_7Banks   BEAR_STRESS         339       0.289249   -0.413984       -0.566786           0.152801        0.336411      -1.319769             1.000000
M2_ML_Logistic_PosFilter     BULL_CALM         458       0.390785    0.568071        0.563031           0.005040        0.188879       2.848758             0.783843
M2_ML_Logistic_PosFilter BULL_VOLATILE          36       0.030717   -0.609470        0.196878          -0.806348        0.363043      -1.761417             0.972222
M2_ML_Logistic_PosFilter      SIDEWAYS         339       0.289249   -0.130087       -0.022906          -0.107182        0.194019      -0.825110             0.796460
M2_ML_Logistic_PosFilter   BEAR_STRESS         339       0.289249   -0.376766       -0.566786           0.190019        0.295461      -1.376718             0.684366
 M3_ML_Regime_Hysteresis     BULL_CALM         458       0.390785    0.501289        0.563031          -0.061742        0.181520       2.596354             0.722161
 M3_ML_Regime_Hysteresis BULL_VOLATILE          36       0.030717   -0.686576        0.196878          -0.883453        0.326743      -2.193084             0.672409
 M3_ML_Regime_Hysteresis      SIDEWAYS         339       0.289249   -0.165907       -0.022906          -0.143001        0.131479      -1.490024             0.460659
 M3_ML_Regime_Hysteresis   BEAR_STRESS         339       0.289249   -0.200775       -0.566786           0.366011        0.110365      -2.091019             0.218646
 M5_Hybrid_ML_MultiAgent     BULL_CALM         458       0.390785    0.554016        0.563031          -0.009015        0.184312       2.843090             0.733148
 M5_Hybrid_ML_MultiAgent BULL_VOLATILE          36       0.030717   -0.670628        0.196878          -0.867506        0.325700      -2.151144             0.672412
 M5_Hybrid_ML_MultiAgent      SIDEWAYS         339       0.289249   -0.117322       -0.022906          -0.094416        0.134789      -1.092978             0.461520
 M5_Hybrid_ML_MultiAgent   BEAR_STRESS         339       0.289249   -0.191734       -0.566786           0.375052        0.110717      -2.002700             0.225471
```

## 3. HOSE Transaction-Cost & Slippage Sensitivity Grid (30 / 50 / 80 bps RT)
```text
                strategy  cost_profile  round_trip_bps  total_return      cagr  sharpe_ratio  max_drawdown  calmar_ratio  total_costs_pct  n_executed_trades
       M1_BuyHold_7Banks  Low_30bps_RT            30.0      0.454493  0.083891      0.332202     -0.418957      0.200239         0.000999                  7
       M1_BuyHold_7Banks Base_50bps_RT            50.0      0.453041  0.083659      0.331298     -0.418957      0.199683         0.001996                  7
       M1_BuyHold_7Banks High_80bps_RT            80.0      0.450869  0.083310      0.329944     -0.418957      0.198851         0.003488                  7
M2_ML_Logistic_PosFilter  Low_30bps_RT            30.0      0.381567  0.071969      0.286112     -0.411748      0.174790         0.318210                576
M2_ML_Logistic_PosFilter Base_50bps_RT            50.0      0.145958  0.029727      0.114076     -0.430728      0.069016         0.479008                576
M2_ML_Logistic_PosFilter High_80bps_RT            80.0     -0.134134 -0.030493     -0.142681     -0.459539     -0.066356         0.661175                576
 M3_ML_Regime_Hysteresis  Low_30bps_RT            30.0      0.425207  0.079161      0.371478     -0.296002      0.267436         0.158677                521
 M3_ML_Regime_Hysteresis Base_50bps_RT            50.0      0.298685  0.057804      0.244739     -0.311364      0.185648         0.251112                521
 M3_ML_Regime_Hysteresis High_80bps_RT            80.0      0.129682  0.026565      0.055814     -0.333780      0.079589         0.372342                521
 M5_Hybrid_ML_MultiAgent  Low_30bps_RT            30.0      0.707085  0.121860      0.610921     -0.295113      0.412928         0.189368                535
 M5_Hybrid_ML_MultiAgent Base_50bps_RT            50.0      0.545534  0.098133      0.476732     -0.310433      0.316118         0.298196                535
 M5_Hybrid_ML_MultiAgent High_80bps_RT            80.0      0.331459  0.063488      0.276448     -0.332788      0.190776         0.439024                535
```

## 4. Portfolio Concentration Sensitivity (`top_k` = 2, 3, 4 on M5)
```text
               strategy  top_k  total_return     cagr  sharpe_ratio  sortino_ratio  max_drawdown  calmar_ratio  n_executed_trades  total_costs_pct
M5_Hybrid_ML_MultiAgent      2      0.469371 0.086266      0.400393       0.581280     -0.311364      0.277058                420         0.286931
M5_Hybrid_ML_MultiAgent      3      0.545534 0.098133      0.476732       0.693162     -0.310433      0.316118                535         0.298196
M5_Hybrid_ML_MultiAgent      4      0.467547 0.085976      0.413309       0.591392     -0.325357      0.264250                617         0.295586
```