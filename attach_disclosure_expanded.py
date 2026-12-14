#!/usr/bin/env python3
"""Attach independent disclosure evidence without filling original announce_date/available_date."""
from pathlib import Path
import argparse
import pandas as pd

OFFICIAL_LEVELS={
 'OFFICIAL_DISCLOSURE_CONFIRMED',
 'OFFICIAL_RELEASE_DATE_CONFIRMED',
 'OFFICIAL_FILING_DATE',
 'OFFICIAL_IR_LISTING_DATE',
}
KEY=['ticker','fiscal_period']

def read_table(path):
    p=Path(path)
    if not p.exists():raise FileNotFoundError(p)
    return pd.read_parquet(p) if p.suffix.lower()=='.parquet' else pd.read_csv(p,low_memory=False)

def get_sessions(market, min_ticker_count=4):
    if market is None:return pd.DatetimeIndex([])
    m=read_table(market).copy()
    date_col=next((c for c in ('trading_date','date','time','datetime','timestamp') if c in m.columns),None)
    if date_col is None:raise ValueError('Market file needs a date / trading_date column. Columns: '+', '.join(m.columns))
    col=m[date_col]
    if pd.api.types.is_numeric_dtype(col):
        sample=pd.to_numeric(col,errors='coerce').dropna().median()
        if pd.isna(sample): raise ValueError('All market dates null')
        unit='ms' if sample>1e11 else 's' if sample>1e9 else None
        m['_d']=pd.to_datetime(col,unit=unit,errors='coerce',utc=unit is not None)
    else:
        m['_d']=pd.to_datetime(col,errors='coerce',utc=True if date_col in ('timestamp','datetime','time') else False)
    # Avoid timezone conversion shifting the calendar date: local OHLCV daily dates must be date-like.
    if hasattr(m['_d'].dt,'tz') and m['_d'].dt.tz is not None:
        m['_d']=m['_d'].dt.tz_convert('Asia/Ho_Chi_Minh').dt.tz_localize(None)
    m['_d']=m['_d'].dt.normalize()
    m=m.dropna(subset=['_d'])
    if 'ticker' in m.columns:
        eligible=m.groupby('_d')['ticker'].nunique()
        dates=eligible[eligible>=min_ticker_count].index
    else:
        dates=m['_d'].drop_duplicates().sort_values()
    return pd.DatetimeIndex(sorted(dates))

def next_observed_after(date,sessions):
    if not date or len(sessions)==0:return ''
    d=pd.Timestamp(date)
    later=sessions[sessions>d]
    return later[0].strftime('%Y-%m-%d') if len(later) else ''

def run(source, register, output_dir, market=None):
    data=read_table(source)
    evidence=pd.read_csv(register,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    if not set(KEY).issubset(data.columns):raise ValueError('Raw source missing ticker/fiscal_period')
    if not set(KEY).issubset(evidence.columns):raise ValueError('Register missing ticker/fiscal_period')
    if evidence.duplicated(KEY).any():raise ValueError('Duplicate register keys')
    if len(evidence)!=56:raise ValueError(f'Expected 56 bank-quarter slots, got {len(evidence)}')
    if 'report_basis' in data.columns:
        raise ValueError('Original already has report_basis: inspect schema and adapt manually; do not overwrite inferred metadata')
    if 'statement_type' in data.columns and 'item_code' in data.columns:
        if data.duplicated(KEY+['statement_type','item_code']).any():raise ValueError('Duplicate raw financial keys')
    sessions=get_sessions(market)
    evidence['candidate_safe_session_from_ohlcv']=evidence['publication_date_evidence'].map(lambda v:next_observed_after(v,sessions))
    evidence['candidate_session_evidence']='OBSERVED_OHLCV_NOT_INDEPENDENT_EXCHANGE_CALENDAR' if len(sessions) else 'NO_MARKET_SESSIONS_PROVIDED'
    evidence['official_date_recorded']=evidence['date_evidence_level'].isin(OFFICIAL_LEVELS) & evidence['publication_date_evidence'].ne('')
    evidence['calendar_exchange_verified']=False
    evidence['value_verified']=False
    evidence['pit_eligible']=False
    overlap=set(data.columns)&set(evidence.columns)-set(KEY)
    added=evidence.drop(columns=sorted(overlap))
    out=data.merge(added,on=KEY,how='left',validate='many_to_one')
    assert len(out)==len(data), 'Output row count changed'
    for col in ('announce_date','available_date','availability_status'):
        if col in data:
            original=data[col].reset_index(drop=True).astype('string').fillna('')
            derived=out[col].reset_index(drop=True).astype('string').fillna('')
            if not original.equals(derived):raise AssertionError('Raw column unexpectedly changed: '+col)
    out['fundamental_value_verified_by_filing']=False
    out['pit_model_eligible']=False
    out['research_eligibility']='EXPLORATORY_ONLY'
    dest=Path(output_dir); dest.mkdir(parents=True,exist_ok=True)
    if Path(source).resolve()==(dest/'fundamental_with_disclosure_evidence_exploratory.parquet').resolve():
        raise ValueError('Refuse to overwrite input')
    evidence.to_csv(dest/'evidence_register_with_session_candidates.csv',index=False,encoding='utf-8-sig')
    out.to_parquet(dest/'fundamental_with_disclosure_evidence_exploratory.parquet',index=False)
    out.groupby(['ticker','fiscal_period'],dropna=False).agg(rows=('ticker','size'),filing_date_recorded=('official_date_recorded','max'),pit_eligible=('pit_model_eligible','max')).reset_index().to_csv(dest/'attachment_audit.csv',index=False,encoding='utf-8-sig')
    summary={
       'input_rows':int(len(data)),'output_rows':int(len(out)),
       'official_filing_bank_quarters':int(evidence.official_date_recorded.sum()),
       'matched_raw_rows_with_official_filing_date':int(out.official_date_recorded.fillna(False).sum()),
       'candidate_safe_sessions_populated':int(evidence.candidate_safe_session_from_ohlcv.ne('').sum()),
       'point_in_time_promoted_rows':int(out.pit_model_eligible.sum()),
       'status':'BLOCKED_UNVERIFIED_RAW_VALUES_AND_MISSING_INDEPENDENT_EXCHANGE_CALENDAR',
    }
    import json
    (dest/'execution_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(summary)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='data/research/fund_quarterly_unverified.parquet')
    p.add_argument('--register',default='financial_disclosure_evidence_register_expanded.csv')
    p.add_argument('--market-parquet',default=None)
    p.add_argument('--output-dir',default='outputs/quality/disclosure_expanded')
    a=p.parse_args()
    run(a.source,a.register,a.output_dir,a.market_parquet)
if __name__=='__main__':main()
