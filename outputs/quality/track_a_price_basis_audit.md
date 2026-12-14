# Track A Empirical Price Basis Audit

- **Source**: `C:\Users\USER\Downloads\28102026\data\research\ohlcv_long.parquet` (11,762 rows)
- **`Adj Close` missing rows**: 11,762 / 11,762
- **Max absolute daily return**: 9.94% (moves > 10.5%: 0)
- **Empirical conclusion**: `TRACK_A_EXPLORATORY_ADJUSTED_PROXY` — `Close` has zero unadjusted split/ex-dividend jumps (>10.5%) across 2020–2026 and aligns closely with VCI.

## KBS vs VCI 2024 Cross-Source Check (`abs_pct_difference`, %)
```text
        count      mean       max
ticker                           
ACB       250  0.099752  0.135318
MBB       250  0.160422  0.244101
VCB       250  0.097014  0.109136
```

> **Research Caveat**: Exact dividend-reinvestment rounding differs up to ~0.24% between KBS and VCI. Official publication-grade results still require reconciling `corporate_events` once API/IR records are complete.