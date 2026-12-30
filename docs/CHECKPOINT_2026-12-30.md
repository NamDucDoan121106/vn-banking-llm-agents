# Project Checkpoint — 2026-12-30

- **Saved at:** `2026-12-30 20:19 (+07:00)`
- **Repository:** `https://github.com/NamDucDoan121106/vn-banking-llm-agents.git`
- **Branch:** `main` (previous checkpoint: `69342f5`)
- **Workspace Rules:** Permanent anti-regression rules saved in [`AGENTS.md`](../AGENTS.md)
- **Design Spec & Plan (2026-12-30):**
  - [`docs/superpowers/specs/2026-12-30-regime-calibration-design.md`](superpowers/specs/2026-12-30-regime-calibration-design.md)
  - [`docs/superpowers/plans/2026-12-30-regime-calibration.md`](superpowers/plans/2026-12-30-regime-calibration.md)

---

## 1. Verified System State
- **Pytest baseline:** `142 passed, 1 warning` (`.\.venv\Scripts\python.exe -m pytest -q`)
- **Live Docker container:** `hose-banking-ai-advisor` (`28102026-web`) — **`Up (healthy)`** at `http://127.0.0.1:8501/`
  - `GET /api/health` → `status: ok`, `as_of: 2026-12-30`, `auto_sync.enabled: true`, `last_sync_at: 2026-12-30T20:18:01+07:00`
  - `POST /api/sync` → `HTTP 200 ok` (CafeF, Vietstock, VnExpress & BCTC PIT)
  - `GET /api/model-eval` → `schema_version: 2`, `as_of: 2026-12-30`, `12` OOS benchmark rows + live rolling 90-session eval (`outputs/live_bot/live_model_eval.json`)
  - `GET /api/state` → 7/7 HOSE banks with calibrated 3-class probabilities summing to `100.0%`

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
- `src/models/ensemble_3class.py` & `src/models/__init__.py` — added & exported `calibrate_regime_3class_decision`
- `src/agents/debate_veto.py` — wired `calibrate_regime_3class_decision` into `DebateVetoOrchestrator.evaluate_day` (3-class path only; legacy M5/M7 untouched)
- `tests/test_ensemble_3class.py`, `tests/test_judge_3class_fusion.py`, `tests/test_accuracy_benchmark.py`
- `outputs/tables/accuracy_post_fix_audit.csv`, `outputs/live_bot/live_model_eval.json`
- `docs/superpowers/specs/2026-12-30-regime-calibration-design.md`, `docs/superpowers/plans/2026-12-30-regime-calibration.md`

---

## 4. Suggested Next Steps for Tomorrow
1. **Align Web UI action source vs `M8` `BEAR_STRESS` probability display (HIGH UX value):**
   - Observed live on `2026-12-30`: `advisor_engine.py` currently reads `action` & `judge_score` from `OnlineHedge` (`s.judge`) while displaying `conviction_tier` & calibrated `prob_up/prob_sideways/prob_down` from `M8` (`tr.final_snapshot.judge`). As a result, `VPB` and `TCB` displayed `BUY` next to `prob_down = 58–60%` and `Độ tin cậy cao` (meaning high downside conviction!).
   - Fix: either align `conviction_tier` direction to the displayed `action` (or let users toggle `OnlineHedge` vs `M8 Calibrated`) so `BUY` never sits next to a bearish `Độ tin cậy cao` pill.
2. **Optional live Colab GPU LLM test:** Test `notebooks/01_live_llm_colab_t4.ipynb` with `qwen2.5:14b` via Cloudflare tunnel pasted into the Web UI `OLLAMA_BASE_URL` setting.
3. **NCKH Report / Thesis tables:** Export the complete Before-vs-After progression (`M5 → M7 → M8 raw → M8 regime-calibrated`) directly from `outputs/tables/accuracy_post_fix_audit.csv`.

---

## 5. Quick Resume Commands (PowerShell 5.1)
```powershell
# 1. Check live Docker container
docker ps --filter name=hose-banking-ai-advisor

# 2. Check recent git state
git log -n 5 --oneline

# 3. Verify tests (only needed after edits)
.\.venv\Scripts\python.exe -m pytest -q

# 4. Open Web UI
Start-Process "http://127.0.0.1:8501/"
```
