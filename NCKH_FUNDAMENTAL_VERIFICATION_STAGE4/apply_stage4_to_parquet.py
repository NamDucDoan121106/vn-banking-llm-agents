"""Apply Stage4 auditing metadata onto a *copy* of research Fundamental Parquet.

Requires pandas and a Parquet engine such as pyarrow inside the project's venv.
Runs are stored as auto-numbered run_001, run_002 ... under --output-root.
Never overwrites the input Parquet and never asserts PIT eligibility.
"""
import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

KEYS=['ticker','fiscal_period','statement_type','item_code']
ANNOTATION_COLS=[
 'stage4_document_figure_reference_checked',
 'stage4_document_reference_observation_id',
 'stage4_document_reference_value_vnd_million',
 'stage4_document_reference_url',
 'stage4_document_scope',
 'stage4_raw_feed_report_basis_verified',
 'stage4_raw_feed_provenance_verified',
 'stage4_pit_release_status'
]


def next_run(root):
 root.mkdir(parents=True,exist_ok=True)
 for n in range(1,100000):
  p=root/f'run_{n:03d}'
  try:
   p.mkdir(exist_ok=False)
   return p
  except FileExistsError:continue
 raise RuntimeError('Too many runs in '+str(root))


def apply(source, audit_csv, output_root):
 try:import pandas as pd
 except ImportError as exc:raise RuntimeError('Missing pandas. Run .\\.venv\\Scripts\\python.exe -m pip install pandas pyarrow') from exc
 src=Path(source).resolve(); audit=Path(audit_csv).resolve(); root=Path(output_root).resolve()
 if not src.is_file() or not audit.is_file():raise FileNotFoundError('Source Parquet or Stage4 audit CSV missing')
 if src.suffix.lower()!='.parquet':raise ValueError('Input must be the original unverified Parquet')
 if root == src.parent or root == audit.parent or root in (src,audit):raise ValueError('Choose an independent output-root directory')
 try:raw=pd.read_parquet(src)
 except (ImportError,ValueError) as exc:raise RuntimeError('Cannot read Parquet: install pyarrow into the .venv: python -m pip install pyarrow') from exc
 df=pd.read_csv(audit, dtype=str,keep_default_na=False,encoding='utf-8-sig')
 if len(raw)!=2016 or len(df)!=2016:raise ValueError('Expected 2016 records in source and Stage4 audit')
 for col in KEYS+['value']:
  if col not in raw.columns or col not in df.columns:raise ValueError('Missing required column '+col)
 if raw.duplicated(KEYS).any() or df.duplicated(KEYS).any():raise ValueError('Duplicate Fundamental keys')
 if df['stage4_document_figure_reference_checked'].eq('True').sum()!=13:raise ValueError('Unexpected Stage4 figure count')
 if (df['pit_eligible']!='False').any() or (df['value_verified']!='False').any():raise ValueError('Stage4 audit unexpectedly contains PIT verified values')
 if df['available_date'].ne('').any():raise ValueError('Stage4 audit has non-empty available_date')
 # Verify original values against Stage4 CSV exactly, ignoring safe numeric rendering differences.
 raw_copy=raw.copy()
 raw_copy['_original_order']=range(len(raw_copy))
 audited=df[KEYS+['value']+ANNOTATION_COLS].rename(columns={'value':'_stage4_snapshot_value'})
 conflict=[c for c in ANNOTATION_COLS if c in raw_copy.columns]
 if conflict:raise ValueError('Raw Parquet already contains Stage4 audit columns, use original unmodified Parquet: '+','.join(conflict))
 merged=raw_copy.merge(audited,how='left',on=KEYS,validate='one_to_one',indicator=True)
 if len(merged)!=2016 or not merged['_merge'].eq('both').all():raise ValueError('Rows did not match exact raw keys')
 for a,b in zip(merged['value'],merged['_stage4_snapshot_value']):
  try:
   if Decimal(str(a))!=Decimal(str(b)):raise ValueError('Parquet numeric values do not match Stage4 snapshot. Aborting')
  except InvalidOperation as e: raise ValueError('Invalid numeric value in source') from e
 merged=merged.sort_values('_original_order').drop(columns=['_original_order','_merge','_stage4_snapshot_value'])
 for col in ['available_date','announce_date']:
  if col in merged:merged[f'stage4_original_{col}_PRESERVED_NOT_PIT']=merged[col]
  merged[col]=pd.NaT
 for col in ['value_verified','available_date_verified','pit_eligible','raw_metric_verified','raw_feed_provenance_verified']:
  merged[col]=False
 merged['availability_status']='UNVERIFIED'
 merged['metadata_stage']='STAGE4_SOURCE_FIGURE_AUDIT_EXPLORATORY_ONLY'
 # Create output dir only after all validations passed. Repeat runs never collide.
 run=next_run(root)
 dest=run/'fundamental_stage4_EXPLORATORY_ONLY.parquet'
 try:
  merged.to_parquet(dest,index=False)
 except Exception:
  # Empty failed run is left visible for debugging, not deleted or reused.
  raise
 manifest={'input':str(src),'audit_input':str(audit),'output':str(dest),
  'rows':len(merged),'pdf_figures_matched':13,'pit_eligible_rows':0,'pit_status':'BLOCKED',
  'note':'Exploratory dataset only: no available_date and no verified raw feed provenance.'}
 (run/'execution_summary_stage4_apply.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
 print(json.dumps(manifest,indent=2,ensure_ascii=False))
 return manifest

if __name__=='__main__':
 p=argparse.ArgumentParser(description='Apply Stage4 source-figure auditing to untouched Fundamental Parquet (no PIT promotion)')
 default=Path(__file__).resolve().parent/'outputs'/'fundamental_research_stage4_EXPLORATORY_ONLY.csv'
 p.add_argument('--source',required=True,help='Original data/research/fund_quarterly_unverified.parquet')
 p.add_argument('--audit-csv',default=str(default),help='2016-row Stage4 audited metadata CSV')
 p.add_argument('--output-root',required=True,help='A fresh output base; script creates run_001, run_002, ... automatically')
 a=p.parse_args();apply(a.source,a.audit_csv,a.output_root)
