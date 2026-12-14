NCKH - VNStock 6 migration baseline audit
Created: 2026-12-10T19:44:50.426906+07:00

Files scanned: 89
Parquet files: 50
Parquet read OK: 50
Parquet read errors: 0

Reports:
- file_manifest_sha256.csv: file inventory and SHA-256 fingerprints
- parquet_inventory.csv: compact Parquet inventory
- parquet_inventory.json: detailed columns, dtypes and missing-value counts
- audit_summary.json: runtime and audit metadata

Safety:
- Source data was not modified.
- No network access or API calls were made.
- Reports were written only to this timestamped output directory.

Important:
A matching SHA-256 in a later audit indicates byte-for-byte file identity.
A changed SHA-256 indicates the file bytes changed; it does not by itself
explain why the change occurred.
