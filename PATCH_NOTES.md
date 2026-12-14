# Financial Report Collector patch

This patch adds an independent official-IR PDF discovery/downloader for ACB, BID, CTG, MBB, TCB, VCB, and VPB. Read `README_VI.md` for Vietnamese setup and usage instructions.

It does not modify existing research Parquet files, fundamental raw caches, disclosure-date validation files, or the existing `fundamentals.py` workflow. It records source URLs and SHA-256 hashes, validates PDF signatures, checks robots.txt, and rate-limits requests. An optional Selenium mode is provided for JavaScript-rendered IR pages.

It does not claim that downloaded PDFs, detected report basis, or extracted publication dates have been reconciled. Financial table extraction and point-in-time validation remain a separate audit step.
