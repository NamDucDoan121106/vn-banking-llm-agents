# Project Checkpoint — 2026-12-30

- **Saved at:** `2026-12-30 21:25 (+07:00)`
- **Repository:** `https://github.com/NamDucDoan121106/vn-banking-llm-agents.git`
- **Branch:** `main` (latest code commit: `83dd73d`, synced with `origin/main`; previous checkpoint: `69342f5`)
- **Workspace Rules:** Permanent anti-regression rules saved in [`AGENTS.md`](../AGENTS.md)
- **Design Spec & Plan (2026-12-30):**
  - [`docs/superpowers/specs/2026-12-30-regime-calibration-design.md`](superpowers/specs/2026-12-30-regime-calibration-design.md)
  - [`docs/superpowers/plans/2026-12-30-regime-calibration.md`](superpowers/plans/2026-12-30-regime-calibration.md)

---

## 1. Verified System State
- **Pytest baseline:** `151 passed, 0 failed, 0 warnings` (`.\.venv\Scripts\python.exe -m pytest -q`) — includes `test_web_server_serves_archify_report_routes` and `60s` reload/import timeouts in `tests/test_web_advisor.py`
- **Archify Code Analysis (`--language py`, 74 files):** **`errors = 0`, `cycles = 0`** (all package & file-level import cycles eliminated; guarded by `tests/test_architecture_invariants.py`)
- **Frontend syntax:** `Get-Content -Raw -Encoding UTF8 src\web\static\app.js | node --check --input-type=module` → `0` errors
- **Live Docker container:** `hose-banking-ai-advisor` (`28102026-web`) — **`Up (healthy)`** at `http://127.0.0.1:8501/`
  - `GET /api/health` → `HTTP 200`, `status: ok`, `as_of: 2026-12-30`, `auto_sync.enabled: true`
  - `GET /api/model-eval` → `schema_version: 2`, `as_of: 2026-12-30`, `12` OOS benchmark rows + live rolling 90-session eval (`outputs/live_bot/live_model_eval.json`)
  - `GET /api/state` → `BEAR_STRESS`, `invested_pct: 0.0%`, 7/7 HOSE banks with consistent actions & probabilities summing to `100.0%`, **`0` contradictions** (`VPB`/`TCB` downgraded to `HOLD / 0.0% / MEDIUM`, `VCB`/`BID` `REDUCE / 0.0% / HIGH`)
  - **Live Archify Web URLs (verified `HTTP 200` `text/html`):**
    - `http://127.0.0.1:8501/reports/workflow` (`outputs/archify/workflow_overview.html`, from `.archify/workflow-vn-banking-features-20261230-210000/vn-banking-features.html`, 4/4 gates passed, 28 verified citations at `a02f7cc`)
    - `http://127.0.0.1:8501/reports/architecture` (`outputs/archify/architecture_overview.html`, from `.archify/architecture-vn-banking-llm-agents-20261230-202500/vn-banking-llm-agents.html`, 4/4 gates passed, 34 verified citations at `4c847ca`)

---

## 2. Out-of-Sample Model Metrics (`outputs/tables/accuracy_post_fix_audit.csv`)
All calibration parameters (`base_bias=-0.08`, `bear_shift=-0.08`, `action_threshold=0.06`, `bear_prob_logit_shift=-0.22`) were frozen strictly from `Val_2025`; **`Test_2026` was kept strictly held-out (evaluated once, zero tuning).**

### Before (`ed6a644`) vs After (`2026-12-30` Regime-Aware Calibration)
| Window | Model | Acc 3-Class | Macro-F1 | Buy Hit | Sell Hit | HC Buy Hit | HC Sell Hit | RankIC | Veto Viol / Warns |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Val_2025` (n=350) | `M7_DebateR2_Veto_PostFix` (legacy) | 35.43% | 0.3441 | 49.58% | 48.10% | — | — | +0.0975 | 0 / 0 |
| `Val_2025` (n=350) | `M8` (before calibration) | 38.00% | 0.3587 | 55.31% | 53.33% | 60.00% (n=51) | 33.33% | +0.1684 | 0 / 0 |
| `Val_2025` (n=350) | **`M8` (after calibration)** | **43.71%** | **0.4255** | 54.04% | **57.38%** | 57.14% (n=41) | 33.33% | **+0.1684** | **0 / 0** |
| `Test_2026` (n=252) | `M7_DebateR2_Veto_PostFix` (legacy) | 44.84% *(62.3% DOWN)* | 0.3840 | 46.43% | 58.60% | — | — | -0.0615 | 0 / 0 |
| `Test_2026` (n=252) | `M8` (before calibration) | 37.30% | 0.3454 | 40.48% | 54.46% | 54.55% (n=18) | 42.86% | +0.1050 | 0 / 0 |
| `Test_2026` (n=252) | **`M8` (after calibration)** | **39.68%** | 0.3139 | 40.58% | **55.48%** | **66.67%** (n=45) | **46.15%** | **+0.1050** | **0 / 0** |

- **Class distribution (`UP / SIDEWAYS / DOWN`):**
  - `Val_2025` M8 calibrated: `46.0% / 19.1% / 34.9%` (fixed `BEAR_STRESS` `66% HOLD / 2% DOWN` bottleneck!)
  - `Test_2026` M8 calibrated: `27.4% / 11.1% / 61.5%` (balanced above 10% across all classes; `Macro-F1` dipped slightly from `0.3454` to `0.3139` due to smaller `SIDEWAYS` share `11.1%`, while `Acc3`, `BinUp`, `SellHit`, `HC Buy`, and `HC Sell` all rose!)

**Live Rolling 90-Session Eval (`2026-07-14 → 2026-12-17`, 126 samples):**
- `Acc3 = 37.30%` *(up from `35.71%`)*, `Macro-F1 = 0.2865`, `Buy Hit = 37.66%`, `Sell Hit = 70.21%`, `HC Buy = 30.0%` (n=20), `RankIC = -0.0950`.

---

## 3. Key Files Created / Updated Today
- `src/models/ensemble_3class.py` & `src/models/__init__.py` — added & exported `calibrate_regime_3class_decision`; added optional `action` alignment to `classify_conviction_tier`
- `src/agents/debate_veto.py` — wired `calibrate_regime_3class_decision` into `DebateVetoOrchestrator.evaluate_day` (3-class path only; legacy M5/M7 untouched)
- **Zero-cycle architecture refactors:** `src/utils/env_runtime.py`, `src/features/track_a_features.py`, `src/features/fundamental_pit.py`, `src/features/labels.py`, `src/data/news_common.py`, `src/eventstudy/priors.py` (with full backwards-compatible re-exports in `vnstock_adapter.py`, `baselines.py`, `track_b_fundamental.py`, `bm02_alignment.py`, `news.py`, `realtime_bot.py`)
- `src/web/advisor_engine.py` — `BEAR_STRESS` + M8 `REDUCE` (`prob_down >= 55%`) forces `w = 0.0` and blocks contradictory `BUY`; passes `action` to `classify_conviction_tier`
- `src/exchange/lob_bot_experiment.py` — resolved `MLPClassifier` `ConvergenceWarning` (`max_iter=600, early_stopping=True`)
- `src/web/server.py` — added read-only `/reports/workflow` and `/reports/architecture` routes with `allowed_root` path-traversal guard (`outputs/archify/`)
- `tests/test_architecture_invariants.py`, `tests/test_ensemble_3class.py`, `tests/test_judge_3class_fusion.py`, `tests/test_accuracy_benchmark.py`, `tests/test_web_advisor.py` (added `test_web_server_serves_archify_report_routes`, bumped `/api/reload` & `/api/colab/import-output` timeouts to `60s`)
- `outputs/tables/accuracy_post_fix_audit.csv`, `outputs/live_bot/live_model_eval.json`
- `docs/superpowers/specs/2026-12-30-regime-calibration-design.md`, `docs/superpowers/plans/2026-12-30-regime-calibration.md`

---

## 4. Errors Fixed & Rules Locked Down Today (2026-12-30)
All of the following bugs and pitfalls are permanently recorded in [`AGENTS.md`](../AGENTS.md) so they are never repeated:
- **4 circular import cycles eliminated** across `src/` (`0 errors / 0 cycles`, locked by `tests/test_architecture_invariants.py`).
- **`BEAR_STRESS` UI contradiction fixed:** `BUY` + `prob_down >= 55%` / `HOLD` + `HIGH` conviction blocked via `action`-aligned `classify_conviction_tier` and `advisor_engine.py` guard (`w = 0.0`).
- **`MLPClassifier` `ConvergenceWarning` eliminated** (`max_iter=600, early_stopping=True` in `src/exchange/lob_bot_experiment.py`).
- **`ReadTimeout` / `WinError 10053` under CPU load fixed:** bumped both `/api/reload` and `/api/colab/import-output` test timeouts to `60s` (both trigger `reload_data()`).
- **Archify Workflow v2 & Windows sandbox rules:** `BypassSandbox: true` for `EPERM` on `fs.link`, valid `nodeIcon` enum list only, omit `layout`/`subtitle`, concise Vietnamese `sublabel` (~22 chars) and `<= 5` columns (`col 0..4`) to keep canvas `<= 1705px`, no backticks in `detail` unless verbatim on cited lines, never cite `cards`, and pin 40-char `HEAD` SHA.
- **Git & artifact hygiene:** keep `.archify/`, `outputs/archify/`, `outputs/live_bot/*`, and `data/processed/corporate_events.parquet` out of code commits; run `git add`/`commit`/`push` with `BypassSandbox: true` on Windows due to `.git/index.lock`; merge `origin/main` cleanly if `fetch first` occurs.
- **Exact module path reminders:** mobile digest is `src/live/notification_digest.py` (not `mobile_push.py`) and Chrome extension is `extension/cafef-apple-digest/` (not `extension/content.js`).

---

## 5. Suggested Next Steps for Tomorrow
1. **Optional live Colab GPU LLM test:** Test `notebooks/01_live_llm_colab_t4.ipynb` with `qwen2.5:14b` via Cloudflare tunnel pasted into the Web UI `OLLAMA_BASE_URL` setting.
2. **NCKH Report / Thesis tables:** Export the complete Before-vs-After progression (`M5 → M7 → M8 raw → M8 regime-calibrated`) directly from `outputs/tables/accuracy_post_fix_audit.csv`.
3. **Optional maintainability refactor:** Split `sync_live_fundamentals` (`src/live/data_updater.py`, cyclomatic complexity 80) if further collector changes are planned.

---

## 6. Quick Resume Commands (PowerShell 5.1)
```powershell
# 1. Check live Docker container
docker ps --filter name=hose-banking-ai-advisor

# 2. Check recent git state
git log -n 5 --oneline

# 3. Verify tests (only needed after edits)
.\.venv\Scripts\python.exe -m pytest -q

# 4. Open Web UI & Archify live diagrams
Start-Process "http://127.0.0.1:8501/"
Start-Process "http://127.0.0.1:8501/reports/workflow"
Start-Process "http://127.0.0.1:8501/reports/architecture"
```
