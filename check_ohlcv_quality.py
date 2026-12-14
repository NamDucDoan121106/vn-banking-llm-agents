"""Read-only OHLCV quality audit for vn-llm-agents.
Run from project root: python check_ohlcv_quality.py
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np

SOURCE = Path('data/research/ohlcv_long.parquet')
OUT = Path('outputs/quality')
EXPECTED = ['VCB', 'BID', 'CTG', 'MBB', 'ACB', 'TCB', 'VPB']
COLUMNS = ['date', 'ticker', 'group', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
PRICE = ['Open', 'High', 'Low', 'Close']


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Missing {SOURCE}; run from project root')
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(SOURCE)
    absent = [c for c in COLUMNS if c not in df.columns]
    if absent:
        raise ValueError(f'Missing columns: {absent}')
    df = df[COLUMNS].copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    for col in PRICE + ['Volume', 'Adj Close']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    issues = []
    def flag(mask, code, severity, note):
        subset = df.loc[mask.fillna(False), ['ticker', 'date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
        if len(subset):
            subset['issue'] = code
            subset['severity'] = severity
            subset['note'] = note
            issues.append(subset)

    core = ['date'] + PRICE + ['Volume']
    flag(df[core].isna().any(axis=1), 'MISSING_CORE', 'ERROR', 'Missing date/OHLC/Volume')
    flag(df.duplicated(['ticker', 'date'], keep=False), 'DUPLICATE_TICKER_DATE', 'ERROR', 'Same ticker/date repeated')
    flag(df['date'].notna() & (df['date'].dt.day_of_week >= 5), 'WEEKEND_DATE', 'WARNING', 'Check exchange trading calendar')
    flag((df[PRICE] <= 0).any(axis=1), 'NONPOSITIVE_PRICE', 'ERROR', 'OHLC must be positive')
    flag(df['Volume'] < 0, 'NEGATIVE_VOLUME', 'ERROR', 'Volume negative')
    flag(df['Volume'] == 0, 'ZERO_VOLUME', 'WARNING', 'Check zero volume / suspension')
    flag(df['High'] < df[['Open', 'Low', 'Close']].max(axis=1), 'HIGH_INCONSISTENT', 'ERROR', 'High lower than other OHLC')
    flag(df['Low'] > df[['Open', 'High', 'Close']].min(axis=1), 'LOW_INCONSISTENT', 'ERROR', 'Low higher than other OHLC')
    flag(~df['ticker'].isin(EXPECTED), 'UNEXPECTED_TICKER', 'ERROR', 'Ticker outside research universe')
    expected_group = {**dict.fromkeys(['VCB','BID','CTG'], 'state_owned'), **dict.fromkeys(['MBB','ACB','TCB','VPB'], 'private')}
    flag(df.apply(lambda r: expected_group.get(r['ticker']) is not None and r['group'] != expected_group[r['ticker']], axis=1), 'WRONG_GROUP', 'ERROR', 'Ticker group mismatch')

    # Outliers are review flags, not necessarily errors: splits, dividends, or bad source prices.
    ordered = df.sort_values(['ticker','date']).copy()
    ordered['close_return'] = ordered.groupby('ticker')['Close'].pct_change(fill_method=None)
    outliers = ordered.loc[ordered['close_return'].abs() > 0.20, ['ticker','date','Close','close_return']].copy()
    outliers['review_reason'] = 'Absolute daily close return > 20%; verify corporate actions and source'
    outliers.to_csv(OUT / 'extreme_returns_review.csv', index=False, encoding='utf-8-sig')

    dates_by_ticker = {t: set(df.loc[(df['ticker'] == t) & df['date'].notna(), 'date']) for t in EXPECTED}
    date_union = set.union(*dates_by_ticker.values()) if dates_by_ticker else set()
    missing_dates = [{'ticker': t, 'date': d.strftime('%Y-%m-%d'), 'other_tickers_present': sum(d in dates_by_ticker[x] for x in EXPECTED if x != t)}
                     for t in EXPECTED for d in sorted(date_union - dates_by_ticker[t])]
    missing_table = pd.DataFrame(missing_dates, columns=['ticker','date','other_tickers_present'])
    missing_table.to_csv(OUT / 'cross_ticker_date_gaps.csv', index=False, encoding='utf-8-sig')

    issue_table = pd.concat(issues, ignore_index=True) if issues else pd.DataFrame(columns=['ticker','date','Open','High','Low','Close','Volume','issue','severity','note'])
    issue_table.to_csv(OUT / 'row_issues.csv', index=False, encoding='utf-8-sig')

    all_stats = []
    for ticker in EXPECTED:
        g = df.loc[df.ticker == ticker].sort_values('date')
        all_stats.append({
            'ticker': ticker, 'rows': len(g),
            'first_date': str(g.date.min().date()) if g.date.notna().any() else None,
            'last_date': str(g.date.max().date()) if g.date.notna().any() else None,
            'missing_core_rows': int(g[core].isna().any(axis=1).sum()),
            'duplicate_rows': int(g.duplicated(['ticker','date'],keep=False).sum()),
            'missing_vs_union': len(date_union - dates_by_ticker[ticker]),
            'adj_close_null_rows': int(g['Adj Close'].isna().sum()),
            'zero_volume_rows': int((g['Volume'] == 0).sum()),
            'flat_ohlc_rows': int(g[PRICE].nunique(axis=1).eq(1).sum()),
            'extreme_return_flags': int((outliers['ticker'] == ticker).sum()),
        })
    summary = pd.DataFrame(all_stats)
    summary.to_csv(OUT / 'summary_by_ticker.csv', index=False, encoding='utf-8-sig')
    issue_counts = issue_table.groupby(['severity','issue']).size().reset_index(name='count') if not issue_table.empty else pd.DataFrame(columns=['severity','issue','count'])
    issue_counts.to_csv(OUT / 'issue_counts.csv', index=False, encoding='utf-8-sig')
    report = {
        'source': str(SOURCE), 'rows': len(df), 'expected_tickers': EXPECTED,
        'actual_tickers': sorted(df.ticker.dropna().unique().tolist()),
        'core_missing_rows': int(df[core].isna().any(axis=1).sum()),
        'hard_error_flags': int((issue_table['severity'] == 'ERROR').sum()) if not issue_table.empty else 0,
        'warning_flags': int((issue_table['severity'] == 'WARNING').sum()) if not issue_table.empty else 0,
        'cross_ticker_date_gap_rows': len(missing_table),
        'extreme_return_flags': len(outliers),
        'adj_close_missing_total': int(df['Adj Close'].isna().sum()),
        'caveats': [
            'Cross-ticker gaps are relative to union of downloaded dates, not an official trading calendar.',
            'Source download code drops invalid dates/Close and duplicate dates before saving; this audit cannot recover those source rows.',
            'Adj Close is intentionally missing; do not substitute Close without validating adjustments.',
            'Tests passing does not prove source accuracy or absence of corporate-action distortions.'
        ]
    }
    (OUT / 'quality_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== QUALITY SUMMARY ===')
    print(summary.to_string(index=False))
    print('\n=== ISSUE COUNTS ===')
    print(issue_counts.to_string(index=False) if len(issue_counts) else 'No flagged structural issues')
    print('\nTotal:', len(df), '| Hard error flags:', report['hard_error_flags'], '| Warning flags:', report['warning_flags'])
    print('Cross-ticker date gaps:', len(missing_table), '| Extreme-return review flags:', len(outliers))
    print('Adj Close missing:', report['adj_close_missing_total'])
    print('Reports saved to:', OUT.resolve())
    if report['hard_error_flags']:
        print('AUDIT STATUS: NEEDS FIXES (structural errors found)')
    else:
        print('AUDIT STATUS: STRUCTURAL CHECKS PASSED; review warnings, missing dates and adjustment policy')

if __name__ == '__main__':
    main()