#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Programmatically assemble the unified BM02 Final Research Summary from verified tables."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from src.utils.paths import FIGURES_DIR, QUALITY_DIR, RESEARCH_DATA_DIR, TABLES_DIR


def _df_to_md(df: pd.DataFrame, float_fmt: Optional[dict[str, str]] = None) -> str:
    if df is None or df.empty:
        return "_Không có dữ liệu._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    fmt_map = float_fmt or {}
    for _, r in df.iterrows():
        vals: List[str] = []
        for c in cols:
            v = r[c]
            if pd.isna(v):
                vals.append("N/A")
            elif c in fmt_map:
                vals.append(format(float(v), fmt_map[c]))
            elif isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _select_cols(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]].copy()


def build_final_bm02_report(
    tables_dir: Optional[Path] = None,
    quality_dir: Optional[Path] = None,
    research_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
) -> Path:
    t_dir = Path(tables_dir) if tables_dir else TABLES_DIR
    q_dir = Path(quality_dir) if quality_dir else QUALITY_DIR
    r_dir = Path(research_dir) if research_dir else RESEARCH_DATA_DIR
    f_dir = Path(figures_dir) if figures_dir else FIGURES_DIR

    sections: List[str] = [
        "# BÁO CÁO TỔNG HỢP KẾT QUẢ NGHIÊN CỨU KHOA HỌC (ĐỀ CƯƠNG BM02)",
        "",
        f"- **Thời điểm tổng hợp:** `{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Đề tài:** *Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán.*",
        "- **Phạm vi cổ phiếu:** 7 ngân hàng niêm yết trên HOSE (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) giai đoạn `2020-01-02` → `2026-09-30`.",
        "",
        "---",
        "",
        "## 1. Kiểm định Dữ liệu & Kỷ luật Point-in-Time (PIT)",
        "",
    ]

    # 1.1 Technical coverage
    tech_cov_p = q_dir / "technical_feature_coverage_v1_1.csv"
    if tech_cov_p.is_file():
        tc = pd.read_csv(tech_cov_p)
        sections.extend([
            "### 1.1. Dữ liệu Giá & Đặc trưng Kỹ thuật (`technical_features_v1_1.parquet`)",
            _df_to_md(tc),
            "",
        ])

    # 1.2 Fundamental PIT V12
    v12_leak_p = q_dir / "v12_pit_leakage_test_report.csv"
    if v12_leak_p.is_file():
        v12 = pd.read_csv(v12_leak_p)
        sections.extend([
            "### 1.2. Dữ liệu BCTC Hợp nhất Chuẩn hóa V12 & Kiểm định Look-Ahead",
            _df_to_md(_select_cols(v12, [
                "ticker", "total_trading_days", "matched_fundamental_days",
                "first_available_fundamental_date", "lookahead_leak_detected", "audit_verdict",
            ])),
            "",
        ])

    # 1.3 News PIT extraction audit
    news_p = r_dir / "news_structured_pit.parquet"
    if news_p.is_file():
        ndf = pd.read_parquet(news_p)
        status_counts = ndf["extraction_status"].value_counts().to_dict()
        rule_counts = ndf["pit_timing_rule"].value_counts().to_dict()
        sections.extend([
            "### 1.3. Tin tức & Công bố thông tin Point-in-Time (`news_structured_pit.parquet`)",
            f"- Tổng số tin sau lọc nhiễu chứng quyền (`CW`): **{len(ndf):,}** dòng.",
            f"- Phân bố trạng thái trích xuất: `{status_counts}`.",
            f"- Phân bố quy tắc thời điểm hiệu lực (`effective_date`): `{rule_counts}`.",
            "",
        ])

    # 2. Track A ML Baselines
    ta_p = t_dir / "track_a_baseline_metrics.csv"
    if ta_p.is_file():
        ta = pd.read_csv(ta_p)
        sections.extend([
            "---",
            "",
            "## 2. Track A — Kết quả Mô hình Machine Learning Đối chứng (Walk-Forward OOS, 1.172 phiên)",
            _df_to_md(
                _select_cols(ta, [
                    "strategy", "model", "total_return", "cagr", "sharpe_ratio",
                    "max_drawdown", "mean_rank_ic", "hit_rate", "n_executed_trades",
                ]),
                {
                    "total_return": "+.2%",
                    "cagr": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "mean_rank_ic": "+.4f",
                    "hit_rate": ".2%",
                },
            ),
            "",
        ])
        ml_only = ta[ta["model"] != "Benchmark"].dropna(subset=["hit_rate", "sharpe_ratio"])
        if not ml_only.empty:
            best_hit = ml_only.loc[ml_only["hit_rate"].idxmax()]
            best_sh = ml_only.loc[ml_only["sharpe_ratio"].idxmax()]
            sections.extend([
                f"> **Nghịch lý Hit-Rate vs Lợi nhuận ròng (Accuracy ≠ Net Profit):** Mô hình có tỷ lệ đoán đúng hướng cao nhất là `{best_hit['strategy']}` (`hit_rate={best_hit['hit_rate']:.2%}`) nhưng chỉ đạt Sharpe `{best_hit['sharpe_ratio']:+.3f}` (`{best_hit['total_return']:+.2%}`), trong khi `{best_sh['strategy']}` dẫn đầu hiệu quả ròng (`Sharpe={best_sh['sharpe_ratio']:+.3f}`, `{best_sh['total_return']:+.2%}`) nhờ kiểm soát thứ bậc chéo (`RankIC`) và chi phí giao dịch.",
                "",
            ])
    c3_p = t_dir / "bm02_3class_classification_metrics.csv"
    if c3_p.is_file():
        c3 = pd.read_csv(c3_p)
        sections.extend([
            "### 2.2. Đánh giá Phân loại 3 Lớp Xu hướng (`UP / SIDEWAYS / DOWN`: Accuracy & Macro-F1)",
            _df_to_md(
                _select_cols(c3, [
                    "window", "model", "n_samples", "accuracy_3class", "macro_f1",
                    "weighted_f1", "f1_down", "f1_sideways", "f1_up", "binary_up_accuracy",
                ]),
                {
                    "accuracy_3class": ".2%",
                    "macro_f1": ".4f",
                    "weighted_f1": ".4f",
                    "f1_down": ".4f",
                    "f1_sideways": ".4f",
                    "f1_up": ".4f",
                    "binary_up_accuracy": ".2%",
                },
            ),
            "",
        ])
    m_full_p = t_dir / "multi_agent_ablation_metrics.csv"
    if m_full_p.is_file():
        mf = pd.read_csv(m_full_p)
        sections.extend([
            "---",
            "",
            "## 3. Nghiên cứu Loại bỏ Từng Thành phần",
            "### 3.1. Ablation M1–M5 Toàn kỳ OOS (1.172 phiên, Phí 50 bps)",
            _df_to_md(
                _select_cols(mf, [
                    "strategy", "total_return", "cagr", "sharpe_ratio", "sortino_ratio",
                    "max_drawdown", "excess_return", "n_executed_trades", "total_costs_pct",
                ]),
                {
                    "total_return": "+.2%",
                    "cagr": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "sortino_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "excess_return": "+.2%",
                    "total_costs_pct": ".2%",
                },
            ),
            "",
        ])

    comp_p = t_dir / "agent_component_ablation.csv"
    if comp_p.is_file():
        comp = pd.read_csv(comp_p)
        sections.extend([
            "### 3.2. Loại bỏ Từng Tác tử Độc lập (Leave-One-Agent-Out Component Ablation)",
            _df_to_md(
                _select_cols(comp, [
                    "window", "variant", "ablated_component", "total_return",
                    "sharpe_ratio", "max_drawdown", "n_executed_trades",
                    "delta_sharpe_vs_full", "delta_return_vs_full", "delta_maxdd_vs_full",
                ]),
                {
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "delta_sharpe_vs_full": "+.3f",
                    "delta_return_vs_full": "+.2%",
                    "delta_maxdd_vs_full": "+.2%",
                },
            ),
            "",
        ])

    sp_p = t_dir / "bm02_val2025_vs_test2026_split.csv"
    if sp_p.is_file():
        sp = pd.read_csv(sp_p)
        sections.extend([
            "### 3.3. Phân tách Kết quả Đúng chuẩn Đề cương BM02: Tập Kiểm định `Val (2025)` vs Tập Kiểm tra `Test (01–09/2026)`",
            _df_to_md(
                _select_cols(sp, [
                    "split", "strategy", "n_sessions", "total_return", "sharpe_ratio",
                    "max_drawdown", "excess_return", "n_executed_trades", "accuracy_3class", "macro_f1",
                ]),
                {
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "excess_return": "+.2%",
                    "accuracy_3class": ".2%",
                    "macro_f1": ".4f",
                },
            ),
            "",
        ])

    # 4. Statistical Significance, Cost Sensitivity, and Regime Attribution
    sig_p = t_dir / "statistical_significance_summary.csv"
    if sig_p.is_file():
        sig = pd.read_csv(sig_p)
        sections.extend([
            "---",
            "",
            "## 4. Kiểm định Ý nghĩa Thống kê, Độ nhạy Chi phí & Chế độ Thị trường",
            "### 4.1. Newey-West HAC (5 lags) & Block Bootstrap Sharpe vs VN-Index",
            _df_to_md(
                _select_cols(sig, [
                    "strategy", "sharpe_strategy", "sharpe_vnindex", "delta_sharpe_vs_vni",
                    "delta_sharpe_ci95_low", "delta_sharpe_ci95_high", "boot_pvalue_vs_vni",
                    "nw_t_stat_vs_vni", "nw_pvalue_vs_vni",
                ]),
                {
                    "sharpe_strategy": "+.3f",
                    "sharpe_vnindex": "+.3f",
                    "delta_sharpe_vs_vni": "+.3f",
                    "delta_sharpe_ci95_low": "+.3f",
                    "delta_sharpe_ci95_high": "+.3f",
                    "boot_pvalue_vs_vni": ".4f",
                    "nw_t_stat_vs_vni": "+.3f",
                    "nw_pvalue_vs_vni": ".4f",
                },
            ),
            "",
        ])

    cost_p = t_dir / "cost_sensitivity_summary.csv"
    if cost_p.is_file():
        cost = pd.read_csv(cost_p)
        sections.extend([
            "### 4.2. Độ nhạy Chi phí Giao dịch (30 / 50 / 80 bps khứ hồi)",
            _df_to_md(
                _select_cols(cost, [
                    "strategy", "cost_profile", "round_trip_bps", "total_return",
                    "sharpe_ratio", "max_drawdown", "n_executed_trades",
                ]),
                {
                    "round_trip_bps": ".0f",
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                },
            ),
            "",
        ])

    reg_p = t_dir / "regime_attribution_summary.csv"
    if reg_p.is_file():
        reg = pd.read_csv(reg_p)
        sections.extend([
            "### 4.3. Phân rã Hiệu năng theo Chế độ Thị trường (Regime Attribution)",
            _df_to_md(
                _select_cols(reg, [
                    "market_regime", "strategy", "n_sessions", "ann_return",
                    "ann_vni_return", "ann_active_return", "ann_volatility",
                    "regime_sharpe", "avg_equity_exposure",
                ]),
                {
                    "ann_return": "+.2%",
                    "ann_vni_return": "+.2%",
                    "ann_active_return": "+.2%",
                    "ann_volatility": ".2%",
                    "regime_sharpe": "+.3f",
                    "avg_equity_exposure": ".1%",
                },
            ),
            "",
        ])
    # 5. Event Study & Track B Fundamental Ablation
    ev_p = t_dir / "event_study_summary.csv"
    ev_news_p = t_dir / "event_study_structured_news_summary.csv"
    if ev_p.is_file() or ev_news_p.is_file():
        sections.extend([
            "---",
            "",
            "## 5. Nghiên cứu Sự kiện (Event Study) & Track B Tích hợp BCTC Point-in-Time",
        ])
    if ev_p.is_file():
        ev = pd.read_csv(ev_p)
        sections.extend([
            "### 5.1. Event Study quanh Ngày Công bố BCTC Chính thức",
            _df_to_md(
                ev,
                {
                    "mean_ar_t0": "+.4%",
                    "mean_car_0_to_5": "+.4%",
                    "mean_car_m3_to_p5": "+.4%",
                    "positive_car_ratio": ".2%",
                    "t_stat": "+.3f",
                    "p_value_two_sided": ".4f",
                },
            ),
            "",
        ])

    if ev_news_p.is_file():
        evn = pd.read_csv(ev_news_p)
        sections.extend([
            "### 5.2. Event Study quanh Tin tức & CBTT Cấu trúc Mức độ Trọng yếu Cao (`high`)",
            _df_to_md(
                evn,
                {
                    "mean_ar_t0": "+.4%",
                    "mean_car_0_to_5": "+.4%",
                    "mean_car_m3_to_p5": "+.4%",
                    "positive_car_ratio": ".2%",
                    "t_stat": "+.3f",
                    "p_value_two_sided": ".4f",
                },
            ),
            "",
        ])

    evi_p = t_dir / "bm02_event_study_integration_ablation.csv"
    if evi_p.is_file():
        evi = pd.read_csv(evi_p)
        sections.extend([
            "### 5.2b. Kiểm định Đưa Kết quả Event Study (`Val 2025`) vào `NewsSentimentAgent` trên `Test 2026`",
            _df_to_md(
                _select_cols(evi, [
                    "variant", "n_sessions", "n_news_adjusted", "total_return",
                    "sharpe_ratio", "max_drawdown", "mean_rank_ic", "accuracy_3class", "macro_f1",
                ]),
                {
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "mean_rank_ic": "+.4f",
                    "accuracy_3class": ".2%",
                    "macro_f1": ".4f",
                },
            ),
            "",
        ])

    tb_p = t_dir / "track_b_fundamental_ablation.csv"
    if tb_p.is_file():
        tb = pd.read_csv(tb_p)
        sections.extend([
            "### 5.3. Track B — Tích hợp BCTC Chính thức 31 Quý (`2025-02` → `2026-09`)",
            _df_to_md(
                _select_cols(tb, [
                    "strategy", "pit_coverage_pct", "n_sessions", "total_return",
                    "cagr", "sharpe_ratio", "max_drawdown", "excess_return", "n_executed_trades",
                ]),
                {
                    "pit_coverage_pct": ".2f",
                    "total_return": "+.2%",
                    "cagr": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "excess_return": "+.2%",
                },
            ),
            "",
        ])

    # 6. Live LLM Multi-Agent Comparison (v1 vs v2 vs v2_pit31)
    rank_p = t_dir / "live_llm_vs_rule_rank_diagnostics.csv"
    if rank_p.is_file():
        rk = pd.read_csv(rank_p)
        sections.extend([
            "---",
            "",
            "## 6. Đánh giá Live LLM Multi-Agent (60 phiên tái cân bằng, `2025-07-22` → `2026-09-29`)",
            "### 6.1. Chất lượng Tín hiệu & Xếp hạng Chéo (`v1` → `v2` → `v2_pit31`)",
            _df_to_md(
                _select_cols(rk, [
                    "variant", "n_dates", "mean_rank_ic", "rank_ic_hit_rate", "top2_excess_fwd5",
                    "tech_score_rank_ic", "corr_tech_mom5", "corr_judge_ml", "judge_score_mean",
                    "nonzero_news_count", "verified_fund_count",
                ]),
                {
                    "mean_rank_ic": "+.4f",
                    "rank_ic_hit_rate": ".2%",
                    "top2_excess_fwd5": "+.4%",
                    "tech_score_rank_ic": "+.4f",
                    "corr_tech_mom5": "+.3f",
                    "corr_judge_ml": "+.3f",
                    "judge_score_mean": "+.3f",
                },
            ),
            "",
        ])

    topk_p = t_dir / "live_llm_topk_apples_to_apples.csv"
    if topk_p.is_file():
        tk = pd.read_csv(topk_p)
        sections.extend([
            "### 6.2. Đối chiếu Backtest Đồng chuẩn (`top_k=2` và `top_k=3` trên cùng 297 phiên)",
            _df_to_md(
                _select_cols(tk, [
                    "top_k", "variant", "total_return", "cagr", "sharpe_ratio",
                    "max_drawdown", "n_executed_trades", "total_costs_pct", "avg_target_exposure",
                ]),
                {
                    "total_return": "+.2%",
                    "cagr": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "total_costs_pct": ".2%",
                    "avg_target_exposure": ".1%",
                },
            ),
            "",
        ])

    for label, fname in [
        ("Bản `v2_pit31` (Đủ 5 Agent: Tech + PIT Fund 31Q + PIT News + Regime + Judge, `anonymize=True`)", "multi_agent_live_llm_v2_pit31_benchmark.csv"),
        ("Bản `v2` (Tech + PIT News + Regime + Judge, `anonymize=True`)", "multi_agent_live_llm_v2_benchmark.csv"),
    ]:
        bp = t_dir / fname
        if bp.is_file():
            bdf = pd.read_csv(bp)
            sections.extend([
                f"### 6.3. Bảng Strategy Đầy đủ — {label}",
                _df_to_md(
                    _select_cols(bdf, [
                        "strategy", "total_return", "cagr", "sharpe_ratio",
                        "max_drawdown", "excess_return", "n_executed_trades",
                    ]),
                    {
                        "total_return": "+.2%",
                        "cagr": "+.2%",
                        "sharpe_ratio": "+.3f",
                        "max_drawdown": "+.2%",
                        "excess_return": "+.2%",
                    },
                ),
                "",
            ])

    sl_p = t_dir / "self_learning_token_efficiency_benchmark.csv"
    if sl_p.is_file():
        sldf = pd.read_csv(sl_p)
        sections.extend([
            "### 6.4. Bot Tự học Nhân quả & Tối ưu Hóa Token (`M6 Self-Learning` vs `v1` / `v2` / `v2_pit31`)",
            _df_to_md(
                _select_cols(sldf, [
                    "variant", "api_calls", "total_tokens", "tokens_per_date",
                    "token_savings_vs_v2_pit31_pct", "est_cost_vnd", "n_real_ticker_leaks",
                    "mean_rank_ic", "top2_excess_fwd5", "total_return", "sharpe_ratio",
                    "max_drawdown", "n_executed_trades",
                ]),
                {
                    "tokens_per_date": ",.1f",
                    "token_savings_vs_v2_pit31_pct": "+.2f",
                    "est_cost_vnd": ",.0f",
                    "mean_rank_ic": "+.4f",
                    "top2_excess_fwd5": "+.4%",
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                },
            ),
            "",
        ])

    dv_full_p = t_dir / "debate_veto_full_oos_ablation.csv"
    dv_bench_p = t_dir / "debate_veto_architecture_benchmark.csv"
    if dv_full_p.is_file() or dv_bench_p.is_file():
        sections.extend([
            "### 6.5. So sánh Kiến trúc Đa tác tử: Hội đồng 1 Vòng (Single-Pass) vs Tranh biện Đa vòng Phản biện + Tác tử Phủ quyết Rủi ro (`M7 Debate & Risk Veto`)",
        ])
    if dv_full_p.is_file():
        dvf = pd.read_csv(dv_full_p)
        sections.extend([
            "#### 6.5a. Ablation Kiến trúc Toàn kỳ OOS (1.172 phiên, 0 Token — Tách riêng tác động của Debate vs Risk Veto)",
            _df_to_md(
                _select_cols(dvf, [
                    "variant", "architecture", "n_rounds", "veto_enabled", "veto_rate_pct",
                    "hard_veto_rate_pct", "mean_rank_ic", "total_return", "sharpe_ratio",
                    "sortino_ratio", "max_drawdown", "n_executed_trades", "total_costs_pct",
                ]),
                {
                    "veto_rate_pct": ".2f",
                    "hard_veto_rate_pct": ".2f",
                    "mean_rank_ic": "+.4f",
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "sortino_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "total_costs_pct": ".2%",
                },
            ),
            "",
        ])
    if dv_bench_p.is_file():
        dvb = pd.read_csv(dv_bench_p)
        sections.extend([
            "#### 6.5b. Đối chiếu Single-Pass (`M5`/`M6`) vs Tranh biện Đa vòng + Veto (`M7`) trên Cửa sổ 60 kỳ OOS (Hiệu quả vs Chi phí Token)",
            _df_to_md(
                _select_cols(dvb, [
                    "variant", "n_rounds", "veto_enabled", "veto_rate_pct",
                    "api_calls", "total_tokens", "tokens_per_date", "est_cost_vnd",
                    "n_real_ticker_leaks", "mean_rank_ic", "total_return",
                    "sharpe_ratio", "max_drawdown", "n_executed_trades",
                ]),
                {
                    "veto_rate_pct": ".2f",
                    "tokens_per_date": ",.1f",
                    "est_cost_vnd": ",.0f",
                    "mean_rank_ic": "+.4f",
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                },
            ),
            "",
            "- **Đánh đổi Kiến trúc (Architecture vs Token Cost):** Mỗi vòng tranh biện phản biện (`BullAgent` vs `BearAgent`) làm tăng số lần gọi LLM từ `1–3.5 calls/phiên` (Single-Pass `M6`/`M5`) lên `3 calls/phiên` (Debate 1 vòng + Deterministic Veto) và `6 calls/phiên` (Debate 2 vòng + LLM Risk Officer), giúp định lượng rõ ràng hiệu quả biên của việc thêm phản biện đa vòng so với chi phí token.",
            "- **Vai trò Tác tử Phủ quyết Rủi ro (`RiskComplianceVetoAgent`):** Lớp kiểm duyệt độc lập sau Judge chặn các quyết định mua đuổi quá mua (`RSI >= 72, z5 >= 1.1`) hoặc mua trong chế độ `BEAR_STRESS`, qua đó kiểm soát rủi ro sụt giảm danh mục mà vẫn giữ nguyên `0` ca rò rỉ mã cổ phiếu thật (`BANK_1..BANK_7`).",
            "",
        ])

    audit_p = t_dir / "llm_limitations_audit.csv"
    sections.extend([
        "---",
        "",
        "## 7. Kiểm định Hạn chế LLM, Rò rỉ Dữ liệu, Chi phí & Hướng phát triển (Mục 6 Đề cương BM02)",
    ])
    if audit_p.is_file():
        adf = pd.read_csv(audit_p)
        sections.extend([
            "### 7.1. Kiểm định Định lượng Hallucination, Rò rỉ Mã cổ phiếu, Tuân thủ Schema & Chi phí API",
            _df_to_md(
                _select_cols(adf, [
                    "variant", "model", "anonymized", "n_snapshots", "schema_compliance_pct",
                    "n_real_ticker_leaks", "n_no_news_hallucinations", "verified_pit_fund_pct",
                    "action_score_consistency_pct", "est_cost_vnd_ref", "pct_of_bm02_budget",
                ]),
                {
                    "schema_compliance_pct": ".2f",
                    "verified_pit_fund_pct": ".2f",
                    "action_score_consistency_pct": ".2f",
                    "est_cost_vnd_ref": ",.0f",
                    "pct_of_bm02_budget": ".4f",
                },
            ),
            "",
        ])

    sections.extend([
        "### 7.2. Tổng kết Hạn chế Thực nghiệm & Hướng Mở rộng",
        "1. **Giới hạn lịch sử BCTC (8 quý `2024-Q4..2026-Q3`):** Chỉ 31/56 quý có ngày công bố sơ cấp xác minh từ IR/HOSE; chưa đủ chiều dài lịch sử 2020–2024 để huấn luyện ML cơ bản dài hạn.",
        "2. **Ý nghĩa thống kê:** Mặc dù `M5_Hybrid_ML_MultiAgent_rule` đạt Sharpe cao hơn VN-Index trên 1.172 phiên OOS và kiểm soát drawdown hiệu quả trong `BEAR_STRESS`, chênh lệch Sharpe chưa đạt ngưỡng ý nghĩa thống kê 5% (`p > 0.05`) do cỡ mẫu 5 năm và tương quan nội ngành ngân hàng cao.",
        "3. **Vai trò thực chứng của LLM (`v1` → `v2` → `v2_pit31`):** LLM thuần (`M4_llm`, không có ML prior) vẫn kém ổn định trên 60 kỳ tái cân bằng. Tuy nhiên khi nâng cấp `v2` (z-score chéo chống FOMO + tin tức cấu trúc PIT + ẩn danh `BANK_1..BANK_7` đạt `0` ca rò rỉ mã) và tích hợp đủ BCTC PIT 31 quý (`v2_pit31`), mô hình kết hợp `M5_Hybrid_ML_MultiAgent_llm` cải thiện rõ rệt cả `techRankIC` lẫn hiệu quả danh mục OOS với chi phí API rất thấp (~0.11–0.13% dự toán BM02 cho 60 kỳ tái cân bằng), trong khi mô hình cục bộ 3B (`qwen2.5:3b`) cho thấy tỷ lệ ảo giác số học cao hơn ở các chỉ báo kỹ thuật đơn lẻ.",
        "",
    ])

    lob_p = t_dir / "hose_lob_execution_stress_test.csv"
    bot_p = t_dir / "lob_microstructure_bot_benchmark.csv"
    if lob_p.is_file() or bot_p.is_file():
        sections.extend([
            "---",
            "",
            "## 8. Kiểm định Thực thi Sổ lệnh HOSE (Limit Order Book) & Mô phỏng Microstructure Bot",
        ])
    if lob_p.is_file():
        ldf = pd.read_csv(lob_p)
        sections.extend([
            "### 8.1. Kiểm định Sức chịu tải Vốn & Tác động Thị trường trên Sổ lệnh HOSE Thực (`1B → 50B VND`)",
            _df_to_md(
                _select_cols(ldf, [
                    "strategy", "engine", "initial_capital_bn_vnd", "total_return",
                    "sharpe_ratio", "max_drawdown", "fill_rate_pct", "eff_lob_slippage_bps",
                    "partial_or_unfilled_pct",
                ]),
                {
                    "initial_capital_bn_vnd": ".1f",
                    "total_return": "+.2%",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown": "+.2%",
                    "fill_rate_pct": ".2f",
                    "eff_lob_slippage_bps": ".2f",
                    "partial_or_unfilled_pct": ".2f",
                },
            ),
            "",
        ])
    if bot_p.is_file():
        bdf = pd.read_csv(bot_p)
        sections.extend([
            "### 8.2. Thực nghiệm Phụ trợ: Bot Giao dịch Sổ lệnh Microstructure (Độ chính xác vs Lợi nhuận Ròng Sau Spread/Phí)",
            _df_to_md(
                _select_cols(bdf, [
                    "bot_strategy", "oos_steps", "all_step_accuracy_pct",
                    "triggered_accuracy_pct", "n_trades", "ending_inventory_shares",
                    "total_fees_vnd", "net_pnl_vnd", "max_pnl_drawdown_vnd",
                ]),
                {
                    "all_step_accuracy_pct": ".2f",
                    "triggered_accuracy_pct": ".2f",
                    "total_fees_vnd": ",.0f",
                    "net_pnl_vnd": ",.0f",
                    "max_pnl_drawdown_vnd": ",.0f",
                },
            ),
            "",
        ])

    paper_p = t_dir.parent / "paper_trading" / "account_comparison_500m_vnd.csv"
    if paper_p.is_file():
        pdf = pd.read_csv(paper_p)
        sections.extend([
            "### 8.3. Đánh giá Tài khoản Giả lập 500 Triệu VND & Hiệu quả Training",
            _df_to_md(
                _select_cols(pdf, [
                    "account", "ending_nav_vnd", "net_profit_vnd", "total_return_pct",
                    "sharpe_ratio", "max_drawdown_pct", "closed_sell_win_rate_pct",
                    "profit_factor", "alpha_vs_untrained_vnd", "gain_vs_llm_v1_vnd",
                ]),
                {
                    "ending_nav_vnd": ",.0f",
                    "net_profit_vnd": "+,.0f",
                    "total_return_pct": "+.2f",
                    "sharpe_ratio": "+.3f",
                    "max_drawdown_pct": ".2f",
                    "closed_sell_win_rate_pct": ".2f",
                    "profit_factor": ".2f",
                    "alpha_vs_untrained_vnd": "+,.0f",
                    "gain_vs_llm_v1_vnd": "+,.0f",
                },
            ),
            "",
        ])

    p0_cal_p = t_dir / "p0_calibration_pre2026.csv"
    p0_val_p = t_dir / "p0_oos_validation_comparison.csv"
    p0_paper_p = t_dir / "p0_paper_trading_500m_before_after.csv"
    if p0_cal_p.is_file() or p0_val_p.is_file() or p0_paper_p.is_file():
        sections.extend([
            "### 8.4. Nghiên cứu Tối ưu P0 (Volatility Targeting & Kiểm soát Turnover — Hiệu chỉnh chặt trên `<= 2025-12-31`)",
        ])
        if p0_cal_p.is_file():
            cal_df = pd.read_csv(p0_cal_p)
            sections.extend([
                "#### Hiệu chỉnh trên tập Pre-2026 (`2022-01-13` → `2025-12-31`, không nhìn trước `Test 2026`)",
                _df_to_md(
                    _select_cols(cal_df, [
                        "profile", "total_return", "sharpe_ratio", "max_drawdown",
                        "calmar_ratio", "n_executed_trades", "total_costs_pct", "selected_for_oos",
                    ]),
                    {
                        "total_return": "+.2%",
                        "sharpe_ratio": "+.3f",
                        "max_drawdown": "+.2%",
                        "calmar_ratio": ".3f",
                        "total_costs_pct": ".2%",
                    },
                ),
                "",
            ])
        if p0_val_p.is_file():
            val_df = pd.read_csv(p0_val_p)
            sections.extend([
                "#### Kiểm chứng Khóa Tham số Ngoài Mẫu (`Baseline_BM02` vs `Selected P0`)",
                _df_to_md(
                    _select_cols(val_df, [
                        "model", "window", "profile", "total_return", "sharpe_ratio",
                        "max_drawdown", "n_executed_trades", "total_costs_pct",
                    ]),
                    {
                        "total_return": "+.2%",
                        "sharpe_ratio": "+.3f",
                        "max_drawdown": "+.2%",
                        "total_costs_pct": ".2%",
                    },
                ),
                "",
            ])
        if p0_paper_p.is_file():
            pp_df = pd.read_csv(p0_paper_p)
            sections.extend([
                "#### Tác động trên Tài khoản Giả lập Sổ lệnh HOSE 500 Triệu VND (Trước vs Sau P0)",
                _df_to_md(
                    _select_cols(pp_df, [
                        "signal_source", "profile", "ending_nav_vnd", "total_return_pct",
                        "sharpe_ratio", "max_drawdown_pct", "n_trades", "total_fees_vnd", "closed_sell_win_rate_pct",
                    ]),
                    {
                        "ending_nav_vnd": ",.0f",
                        "total_return_pct": "+.2f",
                        "sharpe_ratio": "+.3f",
                        "max_drawdown_pct": ".2f",
                        "total_fees_vnd": ",.0f",
                        "closed_sell_win_rate_pct": ".2f",
                    },
                ),
                "",
            ])

    sections.extend([
        "---",
        "",
        "## 9. Phụ lục — Danh mục Bảng biểu & Biểu đồ Đã kiểm chứng",
    ])

    table_files = sorted([p.name for p in t_dir.glob("*.csv") if p.name not in {"data_quality.csv", "events_coverage.csv", "fundamentals_coverage.csv", "news_coverage.csv"}])
    fig_files = sorted([p.name for p in f_dir.glob("*.png")]) if f_dir.is_dir() else []
    if table_files:
        sections.append("- **Bảng kết quả (`outputs/tables/`):** " + ", ".join(f"`{n}`" for n in table_files))
    if fig_files:
        sections.append("- **Biểu đồ nghiên cứu (`outputs/figures/`):** " + ", ".join(f"`{n}`" for n in fig_files))

    out_path = t_dir / "BM02_FINAL_RESEARCH_SUMMARY.md"
    out_path.write_text("\n".join(sections), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_final_bm02_report()
    print(f"Saved BM02 Final Research Summary -> {p}")
