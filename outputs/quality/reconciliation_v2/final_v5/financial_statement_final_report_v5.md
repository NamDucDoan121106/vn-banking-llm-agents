# FINAL V5 - Publication date and raw fundamental alignment audit

- Official source observations: **94**
- Metric candidates source-verified in V4: **34 / 34**
- Review queue decisions in V4: **39**
- Source-verified accounting checks in V4: **12**
- Raw fundamental rows loaded: **2016**
- Alignment comparisons generated: **94**
- Raw dataset stores report_basis: **No**
- Rows marked UNVERIFIED in raw fundamental: **2016**

## Official publication dates established

| Ticker | Official publication date | Conservative next-weekday candidate |
|---|---:|---:|
| BID | 2025-10-30 | 2025-10-31 |
| TCB | 2025-10-21 | 2025-10-22 |

The public release date is supported at day-level. Exact intraday release times were not established. The next-weekday candidate is conservative and should be cross-checked against the project's actual exchange trading calendar before model use.

## Alignment results

```json
{
  "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG": 28,
  "VALUE_MISMATCH": 27,
  "NO_MATCHING_RAW_FUNDAMENTAL_ROW": 24,
  "VALUE_MATCH_CANDIDATE": 13,
  "VALUE_MATCH_BUT_CROSSWALK_PROVISIONAL": 2
}
```

## Interpretation and promotion decision

- Numeric match is a diagnostic only; it does not prove separate/consolidated basis if the raw data lacks a basis field.
- The `BS_LOANS_TO_CUSTOMERS` crosswalk is deliberately marked LOW confidence because the catalog label alone does not resolve gross-versus-net presentation.
- Q3 standalone and 9M YTD income values are compared separately; do not conflate them.
- Cash-flow metrics, deposits, gross loans, provisions and pretax profit are not mapped when the project's standardized fundamental catalog lacks a safe matching code.
- All automatic promotion remains **BLOCKED**. This is intentional: no raw Parquet row was updated.

## Next required project action

Review `financial_statement_fundamental_alignment_v5.csv` and select a single documented report basis and income scope. Then revise the raw data model to carry `report_basis`, `period_scope`, `available_date` and source provenance before producing a new versioned research Parquet.