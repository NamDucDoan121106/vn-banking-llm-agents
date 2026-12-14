"""Safely attach Stage 3 publication-day evidence to unverified Fundamental Parquet. No PIT promotion."""
import argparse, json
from pathlib import Path
EVIDENCE_COLS=('publication_date_evidence','source_url','date_evidence_level',
 'official_date_recorded','independent_exchange_session_status',
 'independent_exchange_session_evidence','model_first_session_conservative','pit_release_status')

def execute(source, register, output_dir):
 import pandas as pd
 src=Path(source).resolve();reg_path=Path(register).resolve();out=Path(output_dir).resolve()
 if src==reg_path or out in (src,reg_path,src.parent,reg_path.parent):
  raise ValueError('Output and source paths must be separate')
 if out.exists():raise FileExistsError(f'Output directory already exists, refusing overwrite: {out}')
 raw=pd.read_parquet(src) if src.suffix.lower()=='.parquet' else pd.read_csv(src)
 reg=pd.read_csv(reg_path,keep_default_na=False,dtype=str)
 if len(raw)!=2016:raise ValueError('Expected 2016 research rows, got '+str(len(raw)))
 if len(reg)!=56 or reg.duplicated(['ticker','fiscal_period']).any() or reg.publication_date_evidence.ne('').sum()!=31:
  raise ValueError('Register not Stage 3 verified 56-bank-quarter / 31-dated snapshot')
 keys=['ticker','fiscal_period','statement_type','item_code']
 if raw.duplicated(keys).any():raise ValueError('Duplicate raw fundamental keys')
 missing=[c for c in ['ticker','fiscal_period',*EVIDENCE_COLS] if c not in reg.columns]
 if missing:raise ValueError('Missing register fields: '+str(missing))
 conflict=[c for c in EVIDENCE_COLS if c in raw.columns]
 for c in conflict:raw[f'raw_{c}_before_stage3']=raw[c]
 raw=raw.drop(columns=conflict)
 merged=raw.merge(reg[['ticker','fiscal_period',*EVIDENCE_COLS]],on=['ticker','fiscal_period'],how='left',indicator=True,validate='many_to_one')
 if not merged['_merge'].eq('both').all():raise ValueError('Missing bank-quarter evidence key')
 merged=merged.drop(columns=['_merge'])
 if len(merged)!=2016 or merged.publication_date_evidence.fillna('').ne('').sum()!=1116:
  raise ValueError('Raw/date coverage mismatch')
 for c in ('available_date','announce_date'):
  if c in merged:merged['raw_'+c+'_before_stage3']=merged[c]
  merged[c]=pd.NaT
 for c in ('available_date_verified','value_verified','pit_eligible','raw_metric_verified'):merged[c]=False
 merged['availability_status']='UNVERIFIED'
 merged['metadata_stage']='DISCLOSURE_STAGE3_EXPLORATORY_NO_PIT_PROMOTION'
 out.mkdir(parents=True,exist_ok=False)
 filename=out/'fundamental_disclosure_stage3_EXPLORATORY_ONLY.parquet'
 merged.to_parquet(filename,index=False)
 summary={'raw_rows':len(merged),'dated_rows':1116,'pit_eligible_rows':0,'pit_status':'BLOCKED','output':str(filename)}
 (out/'execution_summary_stage3_apply.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
 print(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--source',required=True);p.add_argument('--register',required=True);p.add_argument('--output-dir',required=True)
 a=p.parse_args();execute(a.source,a.register,a.output_dir)
