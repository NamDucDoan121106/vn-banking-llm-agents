# Stage 4 - Audit trail of 13 document figures (2026-11-25)

## Sources

1. **TCB (Techcombank)** — [Bank-hosted consolidated financial statements Q3/2025, searchable](https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-consolidated-financial-statements-3q25-searchable.pdf). Source cover defines the period **1 Jan–30 Sep 2025**, bank report basis **consolidated** and unit **VND million**. Direct figures were checked on the PDF's **printed pages 3, 4, 6**, via rendered pages and readable document tables.
2. **BID (BIDV)** — [Bank-issued consolidated financial statements Q3/2025, archived copy](https://static2.vietstock.vn/data/HOSE/2025/BCTC/VN/QUY%203/BID_Baocaotaichinh_Q3_2025_Hopnhat_1.pdf). Document declares **consolidated**, **VND million**, balance as of **30 Sep 2025**, income for **1 Jul–30 Sep 2025** and accumulated Jan–Sep in separate columns. Figures checked from extracted document tables on **printed pages 1, 2, 4**. *A separate rendered screenshot of this large PDF could not be retrieved in the research browser; visual second-pass on the bank-hosted copy remains a manual action.*
3. [BIDV investor reporting page](https://bidv.com.vn/vn/quan-he-nha-dau-tu/bao-cao-va-tai-lieu/). Financial statements and corresponding disclosure dates are indexed here. Do not infer exact first tradable timestamp from the PDF signature or the publication date alone.
4. [Techcombank VAS financial statements page](https://techcombank.com/nha-dau-tu/thong-tin-tai-chinh/bao-cao-tai-chinh-vas). Links bank-published statements; release date is a date, not a certified trading-session availability timestamp.

## Checked value samples (VND million)

| Bank | Financial statement / original scope | Metric | Value | Printed PDF page |
|---|---|---|---:|---:|
| TCB | Balance, 30/09/2025 | Total assets | 1,129,570,458 | 3 |
| TCB | Balance, 30/09/2025 | Total liabilities | 950,139,865 | 4 |
| TCB | Balance, 30/09/2025 | Equity | 179,430,593 | 4 |
| TCB | Balance, 30/09/2025 | Liabilities + equity total | 1,129,570,458 | 4 |
| TCB | Income, standalone Q3/2025 | Net interest income | 9,924,643 | 6 |
| TCB | Income, standalone Q3/2025 | Profit after tax | 6,613,525 | 6 |
| TCB | Income, standalone Q3/2025 | Profit attributable to parent | 6,419,344 | 6 |
| BID | Balance, 30/09/2025 | Total assets | 3,071,970,196 | 1 |
| BID | Balance, 30/09/2025 | Equity | 167,986,701 | 2 |
| BID | Balance, 30/09/2025 | Liabilities + equity total | 3,071,970,196 | 2 |
| BID | Income, standalone Q3/2025 | Net interest income | 15,172,618 | 4 |
| BID | Income, standalone Q3/2025 | Profit after tax | 6,086,910 | 4 |
| BID | Income, standalone Q3/2025 | Profit attributable to parent | 5,952,964 | 4 |

These 13 values **independently match** the Stage3 raw numeric values after `VND / 1,000,000`, and the original reconciliation records' expected units and stated scopes. The full per-row provenance is in `evidence/document_figure_evidence_stage4.csv`.

## What has NOT been certified

- **Raw feed identity and basis:** Stage3 raw has `source=VNStock` but does not carry a statement-specific source document, API response ID/snapshot, `report_basis` (separate vs consolidated), or full lineage. Cross-row numerical patterns can suggest consolidated, but cannot establish it.
- **Raw source release timing and revisions:** A report publication date alone does not prove what the VNStock feed returned at historical trade time; its retrospectively corrected feed values could have changed. To backtest PIT, use dated/snapshotted original releases or verifiable revision history.
- **First tradable session:** Availability requires a reliable publication timestamp (and timezone, where applicable), verified exchange calendar, as-of feature computation rules, and safe price-effect timing. Stage2 validates two observed sessions for Nov 2 2026, not all relevant historical sessions.
- **Full financial universe:** 13 reference numbers are NOT blanket verification of 2,016 raw values. Remaining 81 reconciliation observations have not been advanced to the same documentary figure check.
- **Quarter/flow handling:** Q3's 3-month income is not the 9M year-to-date sum; stock balance values as of Sep 30 are not summed over quarters.

**Decision:** Figures matched, raw-source PIT gate **BLOCKED**. Never mark `value_verified`, `available_date_verified`, or `pit_eligible` as true from Stage4 artifacts.
