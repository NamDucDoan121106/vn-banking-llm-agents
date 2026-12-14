"""Attach independently reviewed Stage 2 disclosure metadata to raw bank fundamentals.

Purely additive output. DOES NOT grant PIT eligibility. No writes to source paths.
Usage: python apply_stage2.py --source data/research/fund_quarterly_unverified.parquet
                              --register financial_disclosure_evidence_register_stage2.csv
                              --output-dir outputs/quality/disclosure_stage2
Requires pandas and pyarrow to write Parquet.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

REQUIRED_REG = {'ticker','fiscal_period','publication_date_evidence','source_url',
                'model_first_session_conservative','independent_exchange_session_status'}

def execute(source,register,output_dir):
    src=Path(source).resolve(); regpath=Path(register).resolve(); out=Path(output_dir).resolve()
    if src==out or regpath==out: raise ValueError('output must not equal source')
    if out==src.parent or out==regpath.parent: raise ValueError('output directory should be separate')
    df=pd.read_parquet(src) if src.suffix.lower()=='.parquet' else pd.read_csv(src)
    reg=pd.read_csv(regpath,keep_default_na=False)
    if not REQUIRED_REG.issubset(reg.columns):raise ValueError(f'Invalid evidence register: {REQUIRED_REG-set(reg.columns)}')
    if reg.duplicated(['ticker','fiscal_period']).any(): raise ValueError('Duplicate register bank-quarter key')
    if df.duplicated(['ticker','fiscal_period','statement_type','item_code']).any():raise ValueError('Duplicate fundamental key')
    if reg['publication_date_evidence'].ne('').sum()!=23: raise ValueError('Stage 2 dated count should be 23; review before running')
    cols=['ticker','fiscal_period','publication_date_evidence','source_url','date_evidence_level',
          'model_first_session_conservative','independent_exchange_session_status',
          'independent_exchange_session_evidence','pit_release_status']
    merged=df.merge(reg[cols],on=['ticker','fiscal_period'],how='left',validate='many_to_one')
    if len(merged)!=len(df): raise AssertionError('Unexpected changed raw row count')
    merged['pit_eligible']=False
    merged['raw_metric_verified']=False
    merged['availability_date_verified']=pd.NA
    merged['metadata_stage']='DISCLOSURE_DATE_EVIDENCE_ONLY'
    out.mkdir(parents=True,exist_ok=True)
    f=out/'fundamental_disclosure_stage2_exploratory.parquet'
    merged.to_parquet(f,index=False)
    reg.to_csv(out/'financial_disclosure_register_stage2.csv',index=False,encoding='utf-8-sig')
    summary={'input_rows':int(len(df)),'output_rows':int(len(merged)),
        'dated_bank_quarters':int(reg.publication_date_evidence.ne('').sum()),
        'dated_rows':int(merged.publication_date_evidence.fillna('').ne('').sum()),
        'external_trade_sessions_proved':int(reg.independent_exchange_session_status.eq('CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER').sum()),
        'pit_eligible_rows':0,'pit_status':'BLOCKED_UNVERIFIED_VALUES_AND_INCOMPLETE_INDEPENDENT_CALENDAR'}
    (out/'execution_summary_stage2.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--register',required=True);a.add_argument('--output-dir',required=True)
    x=a.parse_args();execute(x.source,x.register,x.output_dir)
