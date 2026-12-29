# Multi-Modal 3-Class Calibrated Ensemble & Autonomous Pipeline Implementation Plan

> **For agentic workers:** Execute task-by-task using TDD and verification before completion.

**Goal:** Upgrade the HOSE banking advisor to a zero-leakage multi-modal 3-class calibrated ensemble (`LogReg + HistGB + RF + optional XGBoost`) with unmuted news fusion, high-conviction tiers, and closed-loop rolling self-evaluation in Docker/Web/Mobile.

**Architecture:** `src/models/ensemble_3class.py` builds strictly PIT multimodal features (36 technical + 11 sector/regime + 8 PIT fundamentals + 3 PIT rolling news) and outputs calibrated 3-class probabilities `(DOWN, SIDEWAYS, UP)`. `JudgeAgent`, `MultiAgentOrchestrator`, and `DebateVetoOrchestrator` consume those probabilities with an unmuted `abs(news.score) >= 0.08` gate and surface `conviction_tier` (`HIGH` / `MEDIUM` / `CAUTIOUS`). The autonomous 30-minute Docker loop retrains on matured labels, caches rolling 90-session self-evaluation, and renders probabilities and OOS metrics on Web & Mobile.

**Tech Stack:** Python, pandas, numpy, scikit-learn, optional xgboost, pydantic, stdlib HTTP server, vanilla JS/CSS, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-29-accuracy-auto-pipeline-design.md`

## Checklist
- [ ] Step 0: Spec and plan recorded
- [ ] Step 1: `src/models/ensemble_3class.py` + `tests/test_ensemble_3class.py` (TDD)
- [ ] Step 2: Unmuted news gate & 3-class fusion in `schemas.py`, `specialists.py`, `orchestrator.py`, `debate_veto.py` + `tests/test_judge_3class_fusion.py` (TDD)
- [ ] Step 3: `src/experiments/accuracy_audit.py` + `tests/test_accuracy_benchmark.py` (Val_2025 & held-out Test_2026)
- [ ] Step 4: Live pipeline (`realtime_bot.py`), API (`advisor_engine.py`, `server.py`), Mobile Push (`notification_digest.py`) + tests
- [ ] Step 5: Web UI probability bars, conviction pills, and rolling self-eval card (`index.html`, `styles.css`, `app.js`)
- [ ] Step 6: Full `pytest -q`, Docker rebuild & health probe, live API probe, commit & push `origin/main`
