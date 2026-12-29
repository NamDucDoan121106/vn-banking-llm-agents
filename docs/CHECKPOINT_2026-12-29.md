# Project Checkpoint — 2026-12-29

- **Saved at:** `2026-12-29 21:20 (+07:00)`
- **Repository:** `https://github.com/NamDucDoan121106/vn-banking-llm-agents.git`
- **Branch / Latest Code Commit:** `main` @ `ed6a644` (`feat: upgrade to multimodal 3-class ensemble, unmuted news fusion, and live rolling self-eval`)
- **Workspace Rules:** Permanent anti-regression rules saved in [`AGENTS.md`](../AGENTS.md)
- **Design Spec & Plan:**
  - [`docs/superpowers/specs/2026-12-29-accuracy-auto-pipeline-design.md`](superpowers/specs/2026-12-29-accuracy-auto-pipeline-design.md)
  - [`docs/superpowers/plans/2026-12-29-accuracy-auto-pipeline.md`](superpowers/plans/2026-12-29-accuracy-auto-pipeline.md)

---

## 1. Verified System State
- **Pytest baseline:** `141 passed, 1 warning` (`.\.venv\Scripts\python.exe -m pytest -q`)
- **Frontend syntax:** `Get-Content -Raw -Encoding UTF8 src\web\static\app.js | node --check --input-type=module` → `0` errors
- **Live Docker container:** `hose-banking-ai-advisor` (`28102026-web`) — **`Up (healthy)`** at `http://127.0.0.1:8501/`
  - `GET /api/health` → `status: ok`, `as_of: 2026-12-29`, `auto_sync.enabled: true` (30-min cycle across 7 sources: CafeF OHLCV/BCTC/Sự kiện/CBTT/RSS, Vietstock RSS, VnExpress RSS)
  - `GET /api/model-eval` → `schema_version: 2`, `12` OOS benchmark rows + live rolling 90-session eval (`outputs/live_bot/live_model_eval.json`)
  - `GET /api/state` → 7/7 HOSE banks with finite 3-class probabilities summing to `99.9–100.1%`, `conviction_tier`, `conviction_tier_vi`, and `ml_ensemble_3c`
- **Global plugins active:** `superpowers (enabled, 7.1.0)` with global auto-bootstrap rule at `~/.gemini/config/plugins/superpowers/rules/AGENTS.md`

---

## 2. Out-of-Sample Model Metrics (`outputs/tables/accuracy_post_fix_audit.csv`)
All model hyperparameters (`decay=0.25`, weights `0.30/0.30/0.20/0.20`, thresholds) were frozen on `Val_2025`; **`Test_2026` was kept strictly held-out (zero tuning).**

| Window | Model | Acc 3-Class | Macro-F1 | Buy Hit | Sell Hit | HC Buy Hit | RankIC | Veto Violations / Warns |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Val_2025` (n=350) | `ML_Logistic` (legacy) | 31.71% | 0.3171 | 48.08% | 48.28% | — | +0.0753 | 0 / 0 |
| `Val_2025` (n=350) | `ML_Ensemble3C_AllFeat` (new) | **42.29%** | **0.4039** | 51.20% | 52.17% | 44.83% | +0.0941 | 0 / 0 |
| `Val_2025` (n=350) | `M7_DebateR2_Veto_PostFix` (legacy) | 35.43% | 0.3441 | 49.58% | 48.10% | — | +0.0975 | 0 / 0 |
| `Val_2025` (n=350) | **`M8_Ensemble3C_DebateR2_Veto` (new)** | **38.00%** | **0.3587** | **55.31%** | **53.33%** | **60.00%** (n=51) | **+0.1684** | **0 / 0** |
| `Test_2026` (n=252) | `ML_Logistic` (legacy) | 40.08% | 0.3658 | 50.00% | 63.87% | — | -0.0337 | 0 / 0 |
| `Test_2026` (n=252) | `ML_Ensemble3C_AllFeat` (new) | 39.68% | 0.3115 | 38.74% | 54.62% | 46.67% | **+0.0611** | 0 / 0 |
| `Test_2026` (n=252) | `M7_DebateR2_Veto_PostFix` (legacy) | 44.84% *(62.3% DOWN)* | 0.3840 | 46.43% | 58.60% | — | -0.0615 | 0 / 0 |
| `Test_2026` (n=252) | **`M8_Ensemble3C_DebateR2_Veto` (new)** | 37.30% | 0.3454 | 40.48% | 54.46% | **54.55%** (n=18) | **+0.1050** | **0 / 0** |

**Live Rolling 90-Session Eval (`2026-07-13 → 2026-12-16`, 126 samples):**
- `Acc3 = 35.71%`, `Macro-F1 = 0.2665`, `Buy Hit = 36.49%`, `Sell Hit = 56.86%`, `HC Buy = 38.10%` (n=22), `RankIC = +0.0060`.

---

## 3. Key Files Created / Updated Today (`ed6a644`)
- **Ensemble & Conviction:** `src/models/__init__.py`, `src/models/ensemble_3class.py`, `tests/test_ensemble_3class.py`
- **Multi-Agent Fusion & Unmuted News:** `src/agents/schemas.py`, `src/agents/specialists.py`, `src/agents/orchestrator.py`, `src/agents/debate_veto.py`, `tests/test_judge_3class_fusion.py`
- **OOS Audit & Regression Gate:** `src/experiments/accuracy_audit.py`, `tests/test_accuracy_benchmark.py`, `outputs/tables/accuracy_post_fix_audit.csv`
- **Autonomous Live Pipeline & Mobile Push:** `src/live/realtime_bot.py`, `src/live/notification_digest.py`, `outputs/live_bot/live_model_eval.json`, `tests/test_notification_digest.py`
- **Web Backend & UI:** `src/web/advisor_engine.py`, `src/web/server.py`, `src/web/static/index.html`, `src/web/static/styles.css`, `src/web/static/app.js`, `tests/test_web_advisor.py`

---

## 4. Suggested Next Steps for Tomorrow
1. **Rolling prior / regime-conditioned probability calibration (fitted strictly on `Val_2025`):** Investigate whether calibrating class priors by recent VN-Index regime (without peeking at `Test_2026`) closes the bearish `Test_2026` Acc3 gap (`37.30%` vs `44.84%`) while keeping `M8`'s strong positive `RankIC` (`+0.1684` Val / `+0.1050` Test).
2. **Optional live Colab GPU LLM test:** Test `notebooks/01_live_llm_colab_t4.ipynb` with `qwen2.5:14b` via Cloudflare tunnel pasted into the Web UI `OLLAMA_BASE_URL` setting.
3. **NCKH Report / Thesis tables:** Export the clean Before-vs-After comparison (including the academic caveat explaining why `M7`'s `62.3%` bearish bias inflated raw `Acc3` despite negative `RankIC = -0.0615`).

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
