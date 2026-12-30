# Workspace Rules — `vn-banking-llm-agents` (BM02 NCKH)

These rules are automatically loaded on every session in `C:\Users\USER\Downloads\28102026`.
They encode real bugs, regressions, and boundaries discovered during development so they are never repeated.

## Latest Checkpoint
- See [`docs/CHECKPOINT_2026-12-30.md`](docs/CHECKPOINT_2026-12-30.md) for current `151 passed, 0 warnings` test baseline, Archify `0 errors / 0 cycles`, live Docker `as_of=2026-12-30` status, live Archify report routes (`/reports/workflow`, `/reports/architecture`), regime-calibrated M8 OOS metrics (`Val_2025` & held-out `Test_2026`), and next-day resume commands.

---

## 1. Repository, Data & Academic Integrity Boundaries
- **Target repo ONLY:** `https://github.com/NamDucDoan121106/vn-banking-llm-agents.git` (branch `main`). Do NOT apply fixes from unrelated repos (such as `PhamMinh-777/TradingAgents-`) unless the user explicitly switches repos.
- **Frozen research data:** NEVER modify files under `data/research/`.
- **Secrets:** NEVER commit `.env` or `data/live/mobile_push_config.json`.
- **No noisy runtime commits:** When committing code changes, stage explicit files — do NOT blindly `git add .` runtime drift like `data/processed/corporate_events.parquet`, `outputs/live_bot/*`, `.archify/`, or `outputs/archify/` unless intentionally updating them.
- **Zero leakage / no p-hacking:** All feature engineering, model weights, decay factors, and decision thresholds MUST be tuned strictly on `Train (2020–2024)` / `Val_2025 (2025-01-01..2025-12-31)`. Keep `Test_2026 (2026-01-01..2026-09-30)` strictly held-out and report honest OOS numbers (never inflate stock accuracy).

---

## 2. Quantitative Model & Multi-Agent Invariants
- **`HistGradientBoostingClassifier` NaN/constant crash guard:** Always filter `valid_cols = [c for c in feature_cols if notna >= 30 and nunique >= 2]` before fitting, otherwise early all-NaN fundamental columns throw `ValueError: window shape cannot be larger than input array shape`.
- **Keep natural class priors:** Do NOT apply `class_weight="balanced"` in `CalibratedEnsemble3Class` — inverse-frequency balancing dropped `Val_2025` Acc3 from `42.29%` to `35.71%`. Keep natural priors with exponential recency weighting (`decay=0.25`).
- **Optional `xgboost`:** Always wrap `from xgboost import XGBClassifier` in `try/except ImportError` and renormalize weights over `LogReg (0.35) + HistGB (0.40) + RF (0.25)`.
- **Confidence percentage rescaling (`schemas.py` & `debate_veto.py`):** Rescale ONLY when `10.0 <= f <= 100.0 -> f/100.0`; clamp small overshoots (`1.4`, `1.7`) to `1.0` (using `1.0 < f <= 100.0` broke `test_debate_veto_schema_clamping` by turning `1.7` into `0.017`).
- **Unmuted news gate & SIDEWAYS guard (`specialists.py` & `debate_veto.py`):**
  - Keep news gate at `abs(news.score) >= 0.08` (NEVER revert to `>= 0.30`, which silently mutes live news & Event Study priors).
  - Keep SIDEWAYS hold guard at `abs(score) < 0.25` (NOT `0.12`, because `tanh(0.05/0.28) * 0.72/0.78 = 0.163` overrides a dominant `55% SIDEWAYS` vector when specialists are neutral).
- **Hard Veto & Consistency Guard invariants:** `HARD_VETO` must NEVER keep `action="BUY"`, must force `actual_weight_pct = 0.0`, and must set `conviction_tier = "CAUTIOUS"`. `dissent_summary` must be populated whenever specialists disagree (`0` warnings / `0` violations on `Val_2025` & `Test_2026`).
- **`BEAR_STRESS` + `REDUCE` UI contradiction & conviction alignment guard:** Always pass `action=...` to `classify_conviction_tier(...)` so `HOLD` is never `HIGH` and `BUY` against `prob_down > prob_up + 5%` downgrades to `CAUTIOUS`. In `advisor_engine.py`, when `regime == "BEAR_STRESS"`, `debate_veto.final_action == "REDUCE"`, and `prob_down >= 55%`, force `w = 0.0` and downgrade `BUY -> HOLD`.
- **Zero-cycle architecture invariant:** Keep `0 errors / 0 cycles` across `src/` (enforced by `tests/test_architecture_invariants.py`). Never import upward from `src/models`, `src/agents`, or `src/live` into `src/experiments` or `src/reporting` — put shared helpers in leaf modules (`src/utils/env_runtime.py`, `src/features/track_a_features.py`, `src/features/fundamental_pit.py`, `src/features/labels.py`, `src/eventstudy/priors.py`, `src/data/news_common.py`).
- **M8 regime-aware calibration (`calibrate_regime_3class_decision`):** Apply frozen `Val_2025` parameters (`base_bias=-0.08`, `bear_shift=-0.08`, `action_threshold=0.06`, `bear_prob_logit_shift=-0.22`) ONLY on the 3-class path in `DebateVetoOrchestrator` (leaving legacy `M5`/`M7` untouched). Never tune these on `Test_2026`. Constant regime offsets strictly preserve cross-sectional `RankIC`.
- **Exact Pydantic literals (do not guess names):**
  - `FundamentalSignal.pit_status`: `'VERIFIED_PIT'` or `'NO_VERIFIED_FUNDAMENTAL'` (NOT `'UNVERIFIED_EXCLUDED'`).
  - `RegimeSignal.regime`: `'BULL_CALM'`, `'BULL_VOLATILE'`, `'SIDEWAYS'`, or `'BEAR_STRESS'` (NOT `'SIDEWAYS_NORMAL'`).
- **Reload/startup latency guard:** Cache rolling live self-eval at `outputs/live_bot/live_model_eval.json` keyed by `schema_version == 2` and `as_of == latest_date` with `refit_every_days=90` so 30-min syncs and container startup stay fast (`~6s`).
- **Corporate events regex & taxonomy:** Preserve decimal dividend ratio regex (e.g., `100:17.9636`) in `data_updater.py` and keep `"bán ưu đãi"` classified under `"issuance"` in `events.py`.

---

## 3. Editing, Testing & Frontend Pitfalls
- **Unique `edit_file` targets & diff check:** Always verify `edit_file` reports the exact expected number of replacements (never `4` when expecting `2` — e.g., duplicate `</div>\n</section>` in `index.html` duplicated `#modelEvalCard` across tabs!). Check `git diff` after multi-block HTML edits.
- **Check exact test & module filenames before running:**
  - Live bot test is `tests/test_live_realtime_bot.py` (NOT `test_live_bot.py`).
  - Baselines live at `src/experiments/baselines.py` (NOT `src/models/baselines.py` or `src/experiments/track_a_baselines.py`).
  - There is NO `tests/test_agents_llm.py`.
  - Mobile digest/push lives at `src/live/notification_digest.py` (NOT `mobile_push.py`).
  - Chrome extension lives under `extension/cafef-apple-digest/` (NOT `extension/content.js`).
- **Never insert new test functions inside existing test bodies:** When appending a test in `edit_file`, anchor on the very last line of the target test function so assertions are never orphaned (`NameError` regression seen in `test_notification_digest.py`).
- **Validate `app.js` syntax inside Windows sandbox:** `node --check src/web/static/app.js` fails with `ERR_INVALID_PACKAGE_CONFIG` walking up to `C:\Users\USER\package.json`. Use:
  `Get-Content -Raw -Encoding UTF8 src\web\static\app.js | node --check --input-type=module`
- **`/api/reload` & `/api/colab/import-output` test timeouts:** Keep `timeout=60` (NOT `15` or `30`) on BOTH `POST /api/reload` and `POST /api/colab/import-output` in `tests/test_web_advisor.py`, because both call `reload_data()` (refits the 4-model ensemble) and hit `ReadTimeout` / `WinError 10053` under CPU load when Docker is running.
- **Zero sklearn warnings in pytest:** Keep `MLPClassifier(..., max_iter=600, early_stopping=True)` in `src/exchange/lob_bot_experiment.py` to prevent `ConvergenceWarning`.

---

## 4. Docker, PowerShell 5.1 & Vietnamese Copy Rules
- **`Dockerfile` yanked `vnstock 5.x`:** Keep `grep -v '^vnstock' requirements.txt > /tmp/requirements-docker.txt` in `Dockerfile` (all `vnstock` 5.x wheels are yanked on `vnstocks.com`). Live collectors use CafeF/Vietstock/VnExpress directly.
- **Windows PowerShell 5.1 syntax:**
  - Do NOT use `&&` or `||`; use `;` and inspect `$LASTEXITCODE`.
  - For inline Python scripts, always pipe a single-quoted here-string: `@' ... '@ | .\.venv\Scripts\python.exe -`.
  - PowerShell wraps Docker's normal stderr progress lines in red `NativeCommandError` text when using `2>&1`; check exit code and `docker ps` health instead of assuming failure.
  - On Windows, spawned GUI PowerShell windows inside `run_command` get killed by Job Object unless launched with `-Wait` and `IsDaemon: true`.
- **Vietnamese UI & Mobile Push copy:**
  - Plain, investor-friendly Vietnamese; explain financial jargon once in parentheses (e.g., `NIM (biên lãi thuần)`, `ROE (lãi/vốn chủ)`, `CBTT (công bố thông tin)`, `HĐQT (Hội đồng quản trị)`).
  - ZERO emojis in Web UI and Mobile Push output.
  - Do NOT use `"tấn công"` or `"phòng thủ"` in market regime headers.
  - Trim `ntfy` message bodies safely at line boundaries to `<= 3500` UTF-8 bytes (under ntfy's 4096-byte JSON limit).

---

## 5. Archify Diagrams & Git Sandbox Rules (Windows)
- **Archify CLI on Windows sandbox:** `archify finalize` and `code-analysis prepare` fail with `EPERM: operation not permitted, link` inside Standard Sandbox — retry with `BypassSandbox: true` using the identical `toolSummary`.
- **Workflow v2 authoring guards (`schema_version: 2`, `diagram_type: "workflow"`):**
  - Omit `layout` and `subtitle`; keep `meta.title <= 40` units; place `EX` lane LAST with `variant: "exception"` and reserve `type: "security"` strictly for `EX`.
  - Use ONLY valid `nodeIcon` enum values (`sync`, `database`, `brain`, `bot`, `lock`, `chart`, `globe`, `clock`, `stop`, `failure` — NOT `cpu`, `layers`, `shield`, `sliders`, `alert`, `zap`).
  - Keep Vietnamese `sublabel` concise (~22 chars) and compact grid to `<= 5` columns (`col 0..4`) so implicit canvas stays `<= 1705px` (avoids `workflow/node-sublabel-overflow` and `workflow/sublabel-readability`).
  - Never cite `cards`; never put backtick-quoted identifiers in `detail` prose unless verbatim on the cited lines; pin `meta.repository.revision` to the exact 40-char `git rev-parse HEAD` SHA.
- **Git inside Windows sandbox:** `.git/index.lock` fails with `Permission denied` inside Standard Sandbox — run `git add`/`commit`/`push` with `BypassSandbox: true`, and if `git push` returns `fetch first`, merge `origin/main` cleanly before pushing.
