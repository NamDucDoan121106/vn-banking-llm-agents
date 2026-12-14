# Stage 5 — Point-in-Time validation methodology and risk controls

## Research hypothesis
A financially accurate historical figure is **not necessarily historically available** at the backtest decision time. The data's *valid time* (fiscal quarter date) differs from its *system/knowledge time* (public release and vendor snapshot).

## Temporal schema

- `fiscal_period`: reporting period, e.g. `2025-Q3`. It is **not** a release date.
- `publication_date_evidence`: bank-published day when documentary information was disclosed, e.g. TCB `2025-10-21`.
- `verified_session_date`: independently observed stock-market trading session **strictly after** that release day, e.g. TCB `2025-10-22`.
- `candidate_at_eod_vn`: **policy** at `16:00 +07:00` for a verified session. It is not the observed report release timestamp or a broker’s executable quote.
- `available_date`: **remains empty** for all Stage5 Fundamental rows because evidence of raw vendor record first availability and revision is absent.
- `pit_eligible`: **False** for all 2016 raw rows, and False for all 13 report-origin review candidates.

**No-lookahead constraint** (for future row i): the record version used must have independent original publication evidence at time ≤ signal timestamp, remain identical to the archived source version at that time, and have source/basis/scope and market-session alignment proven. In this project’s conservative **date-only** mode the chosen signal session date must be strictly greater than publication date.

## Financial semantics

- Stocks/balances (`balance`): **period-end stock** as of 30 Sep 2025; never sum over quarters.
- Income (`income`): **three-month QTD** for Q3, not nine-month YTD. If an official report supplies only YTD, derive QTD only with prior YTD from compatible revisions and matching basis; retain evidence of both inputs.
- Units: raw `VNĐ` ➝ `VND million` by dividing by `1,000,000`; verify exact numeric equivalence using Decimal.
- Source `report_basis`: source documents for the 13 figure checks are *CONSOLIDATED*, but the raw feed lacks an **explicit original basis**. Matching numbers cannot replace that metadata.
- Corrected/retrospectively-restated figures: an archived official document *first version* and any revision history need to be identified before reconstructing PIT.

## Quality gate / anti-leakage

1. Preserve 2016 rows, 56 bank-quarter pairs, 13 figure checks and 94 previous reconciliations.
2. Enforce one-to-one `(ticker, fiscal_period, statement_type, item_code)` for raw metadata to prevent join explosion.
3. Reject PDF/raw figure mismatch, invalid units, duplicates, unexpected pre-approved PIT flags or nonempty historical available_date.
4. Reject suspicious independent-session annotations: date ≤ disclosure date, mismatch to Stage3 official date, untrusted URL, secondary source falsely presented as official HOSE.
5. Keep every new CSV marked `EXPLORATORY_ONLY` / `CANDIDATES_NOT_PIT`.
6. Enforce no training/backtest on Stage5 Fundamental using `guard_backtest.py` and row flags; cannot bypass merely by editing approval flags.
7. Parquet output is from original immutable raw, validates exact values via Decimal, verifies audit input digests, clears `available_date` and PIT flags and writes a new numbered output directory.
8. Do not derive 2025 daily market calendars from OHLCV itself; Stage5 two new dates are backed by HOSE primary documents.
9. Stage3 two 2026 Q3 sessions have independent *secondary* evidence; preserve rather than upgrading those to HOSE official.

## Open risks (highest priority)

| Risk | Impact | Mitigation | Status |
|---|---|---|---|
| Vendor history not reconstructable / silent restatement | hindsight and inflated results | historic feed snapshot, response hash/revision log or use document-first archival sources instead | **BLOCKED** |
| Historic document first version not pinned | modified PDF might be attributed to earlier disclosure | trusted archive, signed original version, hash and publisher history | **BLOCKED** |
| Feed report basis missing | separate/consolidated mix | original API response metadata; independent row mapping | **BLOCKED** |
| Financial figures not checked for 2003 remaining rows | inaccurate features | document figure/financial equation source reconciliation | **BLOCKED** |
| 25 undated bank-quarters | future-looking data | official announcement dates, original source | **BLOCKED** |
| 52 bank-quarter session records not independently verified | uncertain earliest safe EOD | dated independent official daily reports and ticker trade evidence | **BLOCKED** |
| Corporate-action adjustment in OHLCV | target and performance bias | validate split/dividend-adjusted close and execution prices | **PENDING** |
| As-of join and walk-forward leakage | model overstates quality | separate date-aware feature store with cutoffs, purged time split, frozen revisions | **PENDING** |

## Follow-up for data engineer (Stage6)

1. Preserve project version hashes and source PDFs/signed disclosures locally, with timestamps and evidence links.
2. Decide whether `VNSTOCK_RAW_HISTORIC` can ever be certified. If not, take a **new** branch `DOCUMENT_ORIGIN_PIT` and certify it from the versioned issuer documents, not retrofitted raw flags.
3. Expand 13-source pilot into 56 quarters, normalize flow/snapshot distinction and cashflow signs, and verify at row level.
4. Construct `effective_from` **after** independent verified sessions and model signal decision cutoff; construct next executable market session separately.
5. Use versioned as-of join, time split and untouched holdout. Never use an EOD feature to buy at its own day’s open.
6. Record exclusions and missingness instead of silently replacing invalid metrics with future-known data.
