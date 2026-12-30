# Regime-Aware Structural Debiasing & Probability Calibration for M8 — Design Spec

**Date:** 2026-12-30  
**Repository:** `vn-banking-llm-agents` (`C:\Users\USER\Downloads\28102026`)  
**Status:** Approved by user (`yes`)

## Diagnostic Findings (`Train 2020–2024` & `Val_2025` ONLY — Zero `Test_2026` Peek)
1. **Why historical Bayes regime-frequency shift failed:**
   - In `Train (2020–2024)`, `BEAR_STRESS` sessions bounced **46.6% UP** (V-shaped COVID/2022 recoveries), whereas in `Val_2025` `BEAR_STRESS` flipped to **44.6% DOWN / 37.5% UP**.
   - Shifting probabilities toward historical `P_train(y | regime)` therefore pushed predictions backward and reduced `Val_2025` Acc3 (`42.29% → 40.0%–41.4%`).
2. **Root cause of `M8`'s `Val_2025` gap (`38.00%` Acc3, `26.8%` in `BEAR_STRESS`):**
   - **Structural bullish drift:** On the nearly balanced `Val_2025` set (`36% UP / 29% SW / 35% DOWN`), mean debate spread `Bull - Bear` was `+0.1654`, pushing mean `prelim_score = +0.2493` and mean post-veto `final_score = +0.1700`.
   - **`BEAR_STRESS` `HOLD` bottleneck:** Elevated scores sent almost every `BEAR_STRESS` bank into `BUY`, where `HARD_VETO` clamped it to `HOLD` (`66% SIDEWAYS / 2% DOWN` predicted vs `45% DOWN` actual).
   - Meanwhile, cross-sectional ranking of `M8`'s post-veto `final_score` was strong (`RankIC = +0.1684`), proving the defect lay in score-to-action calibration rather than feature quality.

## Approved Approach (Approach A)
- Add `calibrate_regime_3class_decision(...)` in `src/models/ensemble_3class.py`:
  - Debias structural positive drift: `base_bias = -0.08`.
  - Apply extra defensive shift in `BEAR_STRESS`: `bear_shift = -0.08`, and align displayed 3-class probabilities via logit shift `bear_prob_logit_shift = -0.22` (lowers `UP`, raises `DOWN`, keeps simplex sum `== 1.0`).
  - Symmetric action threshold: `action_threshold = 0.06`.
  - Preserve ALL `AGENTS.md` invariants: `SIDEWAYS` dominance guard `abs(cal_score) < 0.25`, `HARD_VETO` never outputs `BUY` / forces `CAUTIOUS`, cross-sectional `RankIC` strictly preserved.
- Wire into `DebateVetoOrchestrator.evaluate_day(...)` ONLY when 3-class probabilities are present (`M8`), leaving legacy `M5` and `M7` untouched.
- Freeze parameters from `Val_2025` (`Acc3 = 43.71%`, `Macro-F1 = 0.4255`, `RankIC = +0.1684` in diagnostic probe) and evaluate **once** on held-out `Test_2026`.

## Global Constraints
- Never modify `data/research/`.
- Never tune parameters on `Test_2026`.
- Never commit `.env`, `data/live/mobile_push_config.json`, or noisy runtime drift.
- Keep all legacy tests & invariants passing (`0` veto violations, `0` consistency warnings).
