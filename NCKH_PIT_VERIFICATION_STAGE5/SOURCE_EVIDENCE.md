# Stage 5 — Evidence provenance & verification limitations

Reviewed 2026-11-25. This ledger records **URL evidence**, not downloaded certified historic PDF binaries. Web retrieval / indexing is not an original archival snapshot or a proof of publication to the public at a precise second.

## A. Bank filing dates (issuer sources)

**TCB Q3/2025:** 2025-10-21 listed for 9M25 financial statements at Techcombank investor relations:  
https://techcombank.com/en/investors/financial-information/financial-statements-vas  
The page lists separate and consolidated signed/searchable reports. Stage4 documentary numeric check drew from the consolidated searchable report:  
https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-consolidated-financial-statements-3q25-searchable.pdf

**BID Q3/2025:** formal disclosure notice dated 2025-10-30, explicitly states separate **and** consolidated Q3/2025 reports were disclosed on 30/10/2025:  
https://bidv.com.vn/wps/wcm/connect/145737da-3936-46cf-9f8a-c69230b2b146/20251030%2B-%2BBID%2B-%2BInterim%2BSeparate%2BFinancial%2BStatements%2BQuarter%2BIII%2B2025.pdf?CACHEID=ROOTWORKSPACE-145737da-3936-46cf-9f8a-c69230b2b146-pEUq0zx&MOD=AJPERES  
The consolidation figure values Stage4 used were from the bank-issued report archived by Vietstock:  
https://static2.vietstock.vn/data/HOSE/2025/BCTC/VN/QUY%203/BID_Baocaotaichinh_Q3_2025_Hopnhat_1.pdf

## B. Official HOSE primary session evidence — NEW IN STAGE5

**22/10/2025, ticker TCB:**
- HOSE *Trading Summary* dated 22/10/2025, shows positive matched exchange turnover:  
https://staticfile.hsx.vn/Uploads/UploadDocuments/2412776/20251022%20Tong%20hop%20thong%20tin%20giao%20dich.pdf
- HOSE *Proprietary Trading (Stocks)* 22/10/2025: **TCB appears with 1,702,700 shares buy, 2,994,000 shares sell** (these represent proprietary account flow, not total ticker trading volume):  
https://staticfile.hsx.vn/Uploads/UploadDocuments/2412777/20251022%20-%20Thong%20ke%20Giao%20Dich%20Tu%20doanh.pdf

**31/10/2025, ticker BID:**
- HOSE *Trading Summary* dated 31/10/2025, shows market trading (VN-Index close 1639.65):  
https://staticfile.hsx.vn/Uploads/UploadDocuments/2415627/20251031%20Tong%20hop%20thong%20tin%20giao%20dich.pdf
- HOSE *Proprietary Trading (Stocks)* 31/10/2025: **BID appears with 20,200 shares buy, 9,300 shares sell** (proprietary flow, not total ticker trading volume):  
https://staticfile.hsx.vn/Uploads/UploadDocuments/2415629/20251031%20-%20Thong%20ke%20Giao%20Dich%20Tu%20doanh.pdf

Source PDF display caveat: web text for the 22 Oct HOSE reports was indexed and manually checked in text; some screenshot fetches for 22 Oct timed out. The 31 Oct trading summary was also rendered and inspected visually. This distinction is recorded; do not claim that every page has been independently rendered and second-checked.

HOSE proof applies to those **two dated sessions and bank tickers**, not the entire HOSE calendar, not trading execution price data, and not feed revision history.

## C. Carried-forward INDEPENDENT SECONDARY price evidence (Stage3)

**BID 2026-Q3:** 2026-11-02, VCBS:  
https://www.vcbs.com.vn/trung-tam-phan-tich/lich-su-giao-dich?page=2&stock_symbol=BID

**MBB 2026-Q3:** 2026-11-02, Stockbiz:  
https://web.stockbiz.vn/Stocks/MBB/HistoricalQuotes.aspx

These sources were assessed in Stage3 for a specific independent trading session and **remain classified as secondary independent**, never changed to `HOSE_OFFICIAL_DOCUMENT`.

## D. Raw financial feed metadata requirements

VNStock's current financial-report API documentation distinguishes data sources and financial report statements/periods; it does not provide a general warranty that today’s retrospectively retrieved figure is the unchanged value visible in the historical market session:

https://vnstocks.com/docs/vnstock/v6/bao-cao-tai-chinh-fundamental

Do not assume that source configuration from current Vnstock docs matches what the older installed project used. Retrieve original API request logs/cache, data-provider identifiers, report basis, revision ID, capture timestamp and the associated stored response snapshot.

### What would be sufficient to move to review — not automatic authorization

- Original financial document for the exact statement, report basis, quarter/QTD columns, original version identity (archived/signed source), file SHA-256, reliable release proof.
- For retrospective raw-feed PIT: saved source response/snapshot captured in the relevant historical time, with source + report basis metadata and immutable hash. A new download in 2026 cannot substitute for this.
- Independently verified market/ticker session AFTER the announcement date; separate verification of execution session.
- Auditable reviewer and review date, with a signed review ledger and row-level matching of raw value and source figure.

**Do not attach made-up times or hashes. The review template intentionally leaves unknown values blank.**
