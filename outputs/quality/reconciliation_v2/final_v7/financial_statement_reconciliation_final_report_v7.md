# Financial Statement Reconciliation - V7 Basis-aware Review

## Executive result
- V6 source observations reviewed: **94**
- Curated official source facts created: **94** (sidecar only; raw Parquet unchanged)
- Unique observation IDs: **94**
- Raw `report_basis` and `period_scope` columns remain absent.
- Promotion to the primary fundamental Parquet remains **BLOCKED**.

## Why V6 showed numeric mismatches
- The raw 2025Q3 values match the official **consolidated** reports for BID (6 direct-match metrics) and TCB (7 direct-match metrics). This is strong evidence that the BID/TCB raw feed is consolidated, but it is an inference because no raw basis field exists.
- All 39 separate-statement observations are therefore not comparable to this raw feed as if they were separate-basis values. The 17 separate numeric differences should be treated as basis-incompatible comparisons, not automatically as bad source data.
- Four consolidated NCI observations have exactly equal absolute values but opposite signs. This is a sign-convention issue candidate; original raw values must not be overwritten.
- The 24 historical rows requesting 2024Q3 or 2024Q1-Q3 cannot be rebuilt because the raw extract contains 2024Q4 through 2026Q3 only.

## V7 dispositions
- `BASIS_INCOMPATIBLE_SEPARATE_VS_CONSOLIDATED_RAW`: **17**
- `DIRECT_MATCH_RETAIN`: **13**
- `MATCH_BUT_METRIC_SEMANTICS_PROVISIONAL`: **2**
- `MISSING_CANONICAL_CATALOG_ITEM`: **14**
- `RAW_WINDOW_DOES_NOT_COVER_REQUIRED_PERIOD`: **16**
- `SEPARATE_FACT_ONLY_BASIS_AND_HISTORY_GAP`: **8**
- `SEPARATE_FACT_ONLY_CATALOG_GAP`: **14**
- `SIGN_CONVENTION_ONLY_MATCH_REVIEW`: **4**
- `YTD_SUM_MATCH_REVIEW`: **6**

## Evidence quality
- 67 observations are marked `CONFIRMED_FROM_OFFICIAL_BANK_PDF` (BID separate 19, TCB consolidated 28, TCB separate 20).
- 27 BID consolidated observations are marked `CONFIRMED_FROM_BANK_ISSUED_PDF_ARCHIVE_COPY`; the source URL is a Vietstock archive copy of a BIDV-issued report, not a BIDV-hosted URL.
- All 94 source values are preserved with source type, URL, printed page, units, basis, period scope and verification status in `financial_statement_official_facts_v7.csv`.

## Catalog gaps
Four canonical concepts are absent from the supplied catalog: profit before tax, customer deposits, gross customer loans, and loan-loss provision. These need explicit item definitions; gross loans and net loans must remain separate, and loan provision requires a documented contra-asset sign convention.

## Raw coverage
- Observed raw periods: **2024Q4; 2025Q1; 2025Q2; 2025Q3; 2025Q4; 2026Q1; 2026Q2; 2026Q3**
- Each ticker/statement type has an 8-quarter rolling extract from 2024Q4 to 2026Q3; 2024Q1-Q3 is not present.

## Safe next actions
1. Keep original `fund_quarterly_unverified.parquet` unchanged.
2. Use `financial_statement_official_facts_v7.csv` as a separate, source-provenance-rich table for BID/TCB Q3 2025 facts.
3. Add basis metadata only after validating whether the VCI feed is consolidated for all seven banks; BID and TCB have strong numeric evidence, while ACB/CTG/MBB/VCB/VPB remain untested in this reconciliation.
4. Review the NCI sign convention and loan crosswalk before any feature generation.
5. Expand raw history or retain 2024 comparatives as source-only facts; do not fill missing periods with fabricated values.
6. Verify official publication timestamp and exchange next-session calendar before setting point-in-time `available_date`.
