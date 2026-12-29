# Multi-Modal 3-Class Calibrated Ensemble & Autonomous Self-Evaluating Pipeline — Design Spec

**Date:** 2026-12-29  
**Repository:** `vn-banking-llm-agents` (`C:\Users\USER\Downloads\28102026`)  
**Status:** Approved by user (`đồng ý`)

## Intent & Why
The post-fix rule/debate system (`M7_DebateR2_Veto_PostFix`) fixed all 8 prior bugs (`131/131` tests passing) and beat random guessing (`Val_2025` Acc3 `35.43%`, `Test_2026` Acc3 `44.84%`), yet three structural bottlenecks limited real Out-of-Sample accuracy:
1. `JudgeAgent` placed `0.82` weight solely on binary cross-sectional `ML_Logistic`, ignoring non-linear models and absolute 3-class return probabilities (`DOWN < -1%`, `SIDEWAYS [-1%, +1%]`, `UP > +1%`).
2. ML priors used only 36 technical indicators — excluding PIT fundamentals, sector breadth/regime features, and rolling PIT news sentiment.
3. `JudgeAgent` gated news at `abs(news.score) >= 0.30`, silently muting most live news and Event Study prior signals.

## Approved Approach (Approach 1 + High-Conviction Tier from Approach 2)
- **Considered:**
  1. *Multi-Modal 3-Class Calibrated Ensemble + Unmuted News Fusion + Autonomous Rolling Self-Eval* (selected core).
  2. *High-Conviction Selective Filter* (adopted as a `conviction_tier` label: `HIGH` / `MEDIUM` / `CAUTIOUS`, preserving balanced 3-class predictions without SIDEWAYS collapse).
  3. *Always-on External LLM (qwen2.5:14b via Colab Tunnel)* (kept optional via existing `.env` / UI Ollama URL override).
- **Why:** Runs autonomously inside Docker at zero API cost, eliminates single-model bias, unmutes real PIT news/events, and surfaces clear conviction tiers + honest rolling accuracy for retail investors.

## Global Constraints
- **Zero leakage:** Never modify frozen `data/research/` files; never tune hyperparameters or thresholds on `Test_2026` (`2026-01-01..2026-09-30`). All hyperparameters (`decay=0.25`, weights `0.30/0.30/0.20/0.20`, thresholds) are fixed from `Val_2025` validation (`Acc3=42.29%`, `Macro-F1=0.4040`, `RankIC=+0.0955`).
- **Natural class priors:** Do NOT use `class_weight="balanced"` (degraded `Val_2025` Acc3 from `42.29%` to `35.71%`).
- **NaN/constant safety:** Filter `valid_cols` with `notna().sum() >= 30` and `nunique(dropna=True) >= 2` before fitting to prevent `HistGradientBoostingClassifier` binning crashes.
- **Optional XGBoost:** Wrap `xgboost` import in `try/except ImportError`, falling back to `LogReg (0.35) + HistGB (0.40) + RF (0.25)`.
- **Backwards compatibility:** All new fields/arguments have safe defaults so all 131 existing tests keep passing.
- **UI & Copy:** Plain Vietnamese with jargon explained in parentheses, zero emojis in Web/Mobile output, no `"tấn công"` / `"phòng thủ"` in regime headers.
- **Secrets:** Never commit `.env` or `data/live/mobile_push_config.json`.

## Deliverables
1. `src/models/ensemble_3class.py` (`build_multimodal_feature_panel`, `classify_conviction_tier`, `CalibratedEnsemble3Class`, `walk_forward_predict`).
2. `JudgeDecision` probability & conviction fields + unmuted `news >= 0.08` gate + 3-class fusion across `schemas.py`, `specialists.py`, `orchestrator.py`, `debate_veto.py`.
3. `src/experiments/accuracy_audit.py` extended with `ML_Ensemble3C_AllFeat`, `M8_Ensemble3C_DebateR2_Veto`, and high-conviction hit-rate metrics (`hc_buy_hit_rate`, `hc_sell_hit_rate`, `hc_signals`).
4. Autonomous live retraining + cached rolling 90-session self-eval (`outputs/live_bot/live_model_eval.json`, `GET /api/model-eval`, Mobile Push card fields, Web UI probability bars, conviction pills, and self-eval panel).
5. Full test verification, Docker container rebuild/health probe, and push to `origin/main`.
