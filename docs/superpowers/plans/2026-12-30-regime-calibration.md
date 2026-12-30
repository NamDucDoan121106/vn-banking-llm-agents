# Regime-Aware Debiasing & Probability Calibration Plan (2026-12-30)

**Goal:** Fix M8 structural bullish drift and `BEAR_STRESS` `HOLD` bottleneck with Val_2025-validated `calibrate_regime_3class_decision`, verify honestly once on held-out `Test_2026`, rebuild Docker, sync `2026-12-30` live data, and update checkpoint.

**Spec:** `docs/superpowers/specs/2026-12-30-regime-calibration-design.md`

## Checklist
- [ ] Step 0: Record spec & plan
- [ ] Step 1: Implement `calibrate_regime_3class_decision` in `src/models/ensemble_3class.py` + export in `src/models/__init__.py` + unit tests (TDD)
- [ ] Step 2: Wire into `DebateVetoOrchestrator.evaluate_day` (`src/agents/debate_veto.py`) + update `tests/test_judge_3class_fusion.py`
- [ ] Step 3: Run `accuracy_audit` ONCE (honest `Val_2025` & held-out `Test_2026`), update `tests/test_accuracy_benchmark.py`, run full `pytest -q`
- [ ] Step 4: Rebuild Docker `hose-banking-ai-advisor`, sync live `2026-12-30` data via `POST /api/sync`, probe `/api/health`, `/api/model-eval`, `/api/state`
- [ ] Step 5: Write `docs/CHECKPOINT_2026-12-30.md`, update `AGENTS.md`, commit explicit files & push `origin/main`
