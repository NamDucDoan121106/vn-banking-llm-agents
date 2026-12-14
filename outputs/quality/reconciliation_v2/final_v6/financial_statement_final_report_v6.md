# Financial Statement Reconciliation - V6

- Official source observations: **94**
- Fundamental raw rows: **2016**
- Alignment rows: **94**
- Raw `report_basis` column: **False**
- Raw `period_scope` column: **False**
- Availability columns: **{'announce_date': True, 'available_date': True, 'availability_status': True}**

## Scope-correct comparison logic

- Balance-sheet observations use the 2025-Q3 snapshot only.
- Q3 standalone income observations compare only with the raw 2025-Q3 quarter.
- 9M YTD income observations compare with the candidate sum of Q1 + Q2 + Q3 for the same year.
- Historical periods are only assessed when the required raw quarters are present; missing periods are reported explicitly.
- The 9M sum is a candidate quarterly aggregation, not an assumption silently written into the dataset.

## Alignment status counts

| Status | Rows |
|---|---:|
| `NOT_MAPPED_IN_FUNDAMENTAL_CATALOG` | 28 |
| `HISTORICAL_OR_REQUIRED_RAW_PERIODS_UNAVAILABLE` | 24 |
| `NUMERIC_MISMATCH` | 15 |
| `DIRECT_MATCH` | 13 |
| `NUMERIC_MISMATCH_AFTER_SCOPE_CORRECT_AGGREGATION` | 6 |
| `YTD_SUM_MATCH_CANDIDATE` | 6 |
| `NUMERIC_MATCH_BUT_CROSSWALK_PROVISIONAL` | 2 |

## Basis diagnostic

Basis candidates are inferred from multiple numeric matches only. They are not raw metadata and do not authorize rewriting the raw data's report basis.

## Promotion decision

Automatic Parquet promotion is **BLOCKED**. To promote data, the project must store report basis, period scope, source document/page/URL, publication date, and a point-in-time availability rule in a versioned long table.

## Source safety

No PDF, OCR, raw Parquet, V4 baseline or V5 outputs were modified. All outputs are additive under the requested output directory.