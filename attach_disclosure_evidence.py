from pathlib import Path
import argparse
import pandas as pd

def main():
    p=argparse.ArgumentParser(description="Append evidence columns without changing original dataset; never promote PIT automatically")
    p.add_argument('--source',default='data/research/fund_quarterly_unverified.parquet')
    p.add_argument('--register',default='financial_disclosure_evidence_register.csv')
    p.add_argument('--output',default='outputs/quality/disclosure_pilot_2025Q3/fundamental_with_filing_evidence_exploratory.parquet')
    args=p.parse_args()
    data=pd.read_parquet(args.source)
    evidence=pd.read_csv(args.register,dtype=str,keep_default_na=False)
    if evidence.duplicated(['ticker','fiscal_period']).any(): raise ValueError('Duplicate ticker-period in evidence register')
    if data.duplicated(['ticker','fiscal_period','statement_type','item_code']).any(): raise ValueError('Duplicate source key')
    out=data.merge(evidence[['ticker','fiscal_period','publication_date_evidence','publication_evidence_level','source_url','next_weekday_candidate','report_type_evidence']],on=['ticker','fiscal_period'],how='left',validate='many_to_one')
    if len(out)!=len(data): raise AssertionError('Row count changed')
    out['document_publication_verified']=out['publication_evidence_level'].isin(['OFFICIAL_DISCLOSURE_CONFIRMED','OFFICIAL_RELEASE_DATE_CONFIRMED'])
    out['raw_value_verified_against_document']=False
    out['pit_eligible']=False
    out['research_use']='EXPLORATORY_ONLY_NO_PIT_PROMOTION'
    dst=Path(args.output)
    if dst.resolve()==Path(args.source).resolve(): raise ValueError('Refusing to overwrite raw parquet')
    dst.parent.mkdir(parents=True,exist_ok=True)
    out.to_parquet(dst,index=False)
    print(f"Input rows: {len(data)} | Output rows: {len(out)} | Filing evidence attached: {out.document_publication_verified.sum()}")
    print('PIT PROMOTION: BLOCKED; original file untouched')
    print('Output:',dst)

if __name__=='__main__':main()
