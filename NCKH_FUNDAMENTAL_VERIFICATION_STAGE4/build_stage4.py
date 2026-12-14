"""Stage 4 / NCKH: reproducible source-figure audit, NO POINT-IN-TIME PROMOTION.

Pure standard-library Python. Works in Python 3.10+.
Do not modify original raw/Stage3 files; output is confined to outputs/.
The manually reviewed 'document_figure_evidence_stage4.csv' is a fixed
external documentary reference, NOT a verified VNStock feed provenance record.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parent
SNAP = ROOT / 'stage3_snapshot'
EVID = ROOT / 'evidence'
OUT = ROOT / 'outputs'
FILES = {
 'meta': SNAP / 'fundamental_research_metadata_stage3.csv',
 'register': SNAP / 'financial_disclosure_evidence_register_stage3.csv',
 'review': SNAP / 'financial_value_reconciliation_review_stage2_UNCHANGED.csv',
 'triage': SNAP / 'financial_value_reconciliation_TRIAGE_stage3.csv',
 'figures': EVID / 'document_figure_evidence_stage4.csv',
}
RAW_KEYS = ('ticker', 'fiscal_period', 'statement_type', 'item_code')
FALSE = 'False'


def read_csv(path: Path):
 with path.open('r', newline='', encoding='utf-8-sig') as fh:
  return list(csv.DictReader(fh))


def write_csv(path: Path, rows, columns):
 path.parent.mkdir(parents=True, exist_ok=True)
 with path.open('w', newline='', encoding='utf-8-sig') as fh:
  writer = csv.DictWriter(fh, fieldnames=columns, extrasaction='ignore')
  writer.writeheader(); writer.writerows(rows)


def dec(s):
 try: return Decimal(str(s))
 except InvalidOperation as ex: raise ValueError('Invalid decimal number: '+str(s)) from ex


def assert_true(cond, msg):
 if not cond: raise ValueError(msg)


def sha256(p):
 h = hashlib.sha256()
 with p.open('rb') as fh:
  for block in iter(lambda: fh.read(1024 * 1024), b''): h.update(block)
 return h.hexdigest()


def prior_status(e):
 if e['alignment_status'] == 'NOT_MAPPED_IN_FUNDAMENTAL_CATALOG':
  return 'CATALOG_MAPPING_REQUIRED'
 if e['alignment_status'] == 'HISTORICAL_OR_REQUIRED_RAW_PERIODS_UNAVAILABLE':
  return 'RAW_PERIOD_COVERAGE_REQUIRED'
 if e['alignment_status'] in ('NUMERIC_MISMATCH','NUMERIC_MISMATCH_AFTER_SCOPE_CORRECT_AGGREGATION'):
  return 'RECONCILIATION_OR_BASIS_REVIEW_REQUIRED'
 if e['alignment_status'] == 'YTD_SUM_MATCH_CANDIDATE':
  return 'QTD_YTD_SCOPE_PROOF_REQUIRED'
 if e['alignment_status'] == 'NUMERIC_MATCH_BUT_CROSSWALK_PROVISIONAL':
  return 'CROSSWALK_REVIEW_REQUIRED'
 return 'SOURCE_DOCUMENT_AND_RAW_PROVENANCE_REQUIRED'


def execute(root=ROOT):
 root=Path(root)
 snap=root/'stage3_snapshot';ev=root/'evidence';out=root/'outputs'
 paths={k:(snap/v.name if k != 'figures' else ev/v.name) for k,v in FILES.items()}
 raw,reg,review,triage,figs=[read_csv(paths[k]) for k in ['meta','register','review','triage','figures']]
 assert_true(len(raw)==2016,'Stage3 raw metadata expected 2016 records')
 assert_true(len(reg)==56,'Stage3 disclosure register expected 56 rows')
 assert_true(len(review)==len(triage)==94,'Stage3 reconciliation expected 94 records')
 assert_true(len(figs)==13,'Stage4 reviewed figures expected exactly 13')
 assert_true(sum(bool(x['publication_date_evidence']) for x in reg)==31,'Stage3 register expected exactly 31 dated periods')
 assert_true(sum(bool(x['publication_date_evidence']) for x in raw)==1116,'Stage3 metadata expected exactly 1116 dated rows')
 assert_true(all(x['value_verified']=='False' and x['pit_eligible']=='False' and not x['available_date'] for x in raw),'Upstream PIT gate must remain closed')
 assert_true(all(x['raw_value_source_verified_for_pit']=='False' for x in review),'Upstream review unexpectedly contains PIT verified source')
 rkeys=[tuple(x[k] for k in RAW_KEYS) for x in raw]
 assert_true(len(set(rkeys))==len(rkeys),'Duplicate raw keys')
 regkeys=[(x['ticker'],x['fiscal_period']) for x in reg]
 assert_true(len(set(regkeys))==56,'Duplicate disclosure register keys')
 lookup={tuple(x[k] for k in RAW_KEYS):x for x in raw}
 review_ids={x['observation_id']:x for x in review}
 assert_true(len(review_ids)==94,'Duplicate reconciliation IDs')
 figures_by_id={x['observation_id']:x for x in figs}
 assert_true(len(figures_by_id)==13,'Duplicate figure IDs')
 direct_ids={x['observation_id'] for x in review if x['alignment_status']=='DIRECT_MATCH'}
 assert_true(set(figures_by_id)==direct_ids,'Document figures must be precisely the 13 DIRECT_MATCH candidates')
 assert_true({x['observation_id'] for x in triage}==set(review_ids),'Triage IDs differ from review IDs')

 raw_with_reference={};checked=[]
 for oid,fig in figures_by_id.items():
  r=review_ids[oid]
  assert_true(fig['ticker']==r['ticker'] and fig['fiscal_period']==r['period'],'Figure bank/period mismatch '+oid)
  assert_true(fig['metric_code']==r['metric_code'] and fig['item_code']==r['fundamental_item_code'],'Figure mapping mismatch '+oid)
  assert_true(fig['statement_type']==r['fundamental_statement_type'],'Figure statement type mismatch '+oid)
  assert_true(fig['source_document_period_scope']==r['period_scope'],'Figure quarterly scope mismatch '+oid)
  assert_true(fig['source_document_report_basis']=='CONSOLIDATED' and r['report_basis']=='CONSOLIDATED','Non-consolidated value in 13 figure audit '+oid)
  assert_true(fig['source_document_unit']=='VND_MILLION','Wrong PDF unit '+oid)
  assert_true(fig['source_url']==r['official_source_url'],'Figure URL mismatch '+oid)
  assert_true(fig['source_pdf_printed_page']==r['official_printed_page'],'Page reference mismatch '+oid)
  assert_true(fig['fiscal_period']=='2025Q3','Figure reference must be Q3 2025')
  pdf_value=dec(fig['source_pdf_figure_value_vnd_million'])
  assert_true(pdf_value==dec(r['official_value_vnd_million']),'Figure value mismatch with review '+oid)
  key=(r['ticker'],r['period'].replace('Q','-Q'),r['fundamental_statement_type'],r['fundamental_item_code'])
  assert_true(key in lookup,'Missing unique raw mapping: '+oid)
  rr=lookup[key]
  assert_true(rr['unit']=='VNĐ','Expected original VNĐ raw unit for '+oid)
  vnd=dec(rr['value'])
  raw_million=vnd/Decimal(1000000)
  assert_true(raw_million==pdf_value,'Raw figure mismatch with external reference '+oid)
  assert_true(raw_million==dec(r['raw_value_vnd_million']),'Stage3 reconciliation differs from raw source '+oid)
  assert_true(r['scope_method']==('DIRECT_SNAPSHOT' if fig['statement_type']=='balance' else 'DIRECT_QUARTER'),'Balance/income aggregation mismatch '+oid)
  assert_true(fig['source_document_period_scope']==('AS_OF_2025-09-30' if fig['statement_type']=='balance' else 'Q3_STANDALONE_2025'),'Wrong PDF quarter scope '+oid)
  assert_true(r['raw_basis_metadata']=='ABSENT_FROM_RAW_SCHEMA','Unexpected feed-basis status; manually review '+oid)
  assert_true(rr['source']=='VNStock' and not rr['announce_date'] and not rr['available_date'],'Unexpected source/provenance fields '+oid)
  raw_with_reference[key]=fig
  checked.append({
   'observation_id':oid,'ticker':r['ticker'],'fiscal_period':fig['fiscal_period'],
   'metric_code':fig['metric_code'],'statement_type':fig['statement_type'],
   'item_code':fig['item_code'],'pdf_printed_page':fig['source_pdf_printed_page'],
   'pdf_value_vnd_million':str(pdf_value),'raw_value_vnd_million':str(raw_million),
   'absolute_numeric_difference_vnd_million':'0',
   'pdf_figure_checked':'True','raw_numeric_match':'True',
   'report_basis_is_verified_for_raw_feed':'False',
   'raw_feed_provenance_verified':'False',
   'raw_source_publication_timestamp_verified':'False',
   'first_independent_exchange_session_verified_for_this_row':'False',
   'value_verified_for_pit':'False','pit_eligible':'False',
   'capture_method':fig['capture_method'],'source_url':fig['source_url'],
   'status':'DOCUMENT_FIGURE_MATCHED_RAW_FEED_PIT_BLOCKED',
   'next_action':'Verify original VNStock feed basis/report type, source timestamp and source revision; then independently validate first usable trading session'
  })

 full_review=[]
 for r in review:
  k=r['observation_id'];y=dict(r)
  if k in figures_by_id:
   y['stage4_pdf_figure_checked']='True'
   y['stage4_raw_numeric_matches_checked_figure']='True'
   y['stage4_status']='DOCUMENT_FIGURE_MATCHED_RAW_FEED_PIT_BLOCKED'
   y['stage4_next_action']='Original VNStock provenance/report basis, publication timestamp and independent exchange session still required'
  else:
   y['stage4_pdf_figure_checked']='False'
   y['stage4_raw_numeric_matches_checked_figure']='False'
   y['stage4_status']=prior_status(r)
   y['stage4_next_action']=r['v7_interpretation'] or 'Reconcile filing and source values with period scope'
  y['stage4_raw_feed_provenance_verified']='False'
  y['stage4_value_verified_for_pit']='False'
  y['stage4_pit_eligible']='False'
  full_review.append(y)

 annotated=[]
 for row in raw:
  a=dict(row)
  key=tuple(row[k] for k in RAW_KEYS)
  fig=raw_with_reference.get(key)
  a['stage4_document_figure_reference_checked']='True' if fig else 'False'
  a['stage4_document_reference_observation_id']=fig['observation_id'] if fig else ''
  a['stage4_document_reference_value_vnd_million']=fig['source_pdf_figure_value_vnd_million'] if fig else ''
  a['stage4_document_reference_url']=fig['source_url'] if fig else ''
  a['stage4_document_scope']=fig['source_document_period_scope'] if fig else ''
  a['stage4_raw_feed_report_basis_verified']='False'
  a['stage4_raw_feed_provenance_verified']='False'
  a['stage4_pit_release_status']='BLOCKED_RAW_SOURCE_LINEAGE_AND_USABLE_SESSION'
  # Keep explicitly unverified, regardless of numeric/documentary evidence.
  a['value_verified']='False';a['available_date_verified']='False';a['pit_eligible']='False';a['available_date']=''
  a['metadata_stage']='STAGE4_SOURCE_FIGURE_AUDIT_EXPLORATORY_ONLY'
  annotated.append(a)

 controls=[]
 for ticker in ('BID','TCB'):
  d={x['item_code']:dec(x['value'])/Decimal(1000000) for x in raw if x['ticker']==ticker and x['fiscal_period']=='2025-Q3'}
  tests=[
   ('BS_EQUATION',d['BS_TOTAL_ASSETS'],d['BS_TOTAL_LIABILITIES']+d['BS_EQUITY']),
   ('BS_ASSETS_EQ_LIABILITIES_AND_EQUITY',d['BS_TOTAL_ASSETS'],d['BS_TOTAL_LIABILITIES_AND_EQUITY']),
   ('PAT_ATTRIBUTION',d['IS_NET_PROFIT_AFTER_TAX'],d['IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY']+d['IS_MINORITY_INTEREST']),
  ]
  for name,lhs,rhs in tests:
   controls.append({'ticker':ticker,'fiscal_period':'2025-Q3','check':name,
    'left_vnd_million':str(lhs),'right_vnd_million':str(rhs),'difference_vnd_million':str(lhs-rhs),
    'pass_internal_numeric_only':str(lhs==rhs),'source_provenance_verified':'False','pit_verified':'False'})
 assert_true(len(controls)==6 and all(x['pass_internal_numeric_only']=='True' for x in controls),'Internal accounting check did not pass')
 assert_true(len(annotated)==2016 and sum(x['stage4_document_figure_reference_checked']=='True' for x in annotated)==13,'Annotated coverage mismatch')
 assert_true(all(x['pit_eligible']=='False' and x['value_verified']=='False' and not x['available_date'] for x in annotated),'PIT leakage')

 audit_queue=[]
 for rr in checked:
  audit_queue.append({'observation_id':rr['observation_id'],'ticker':rr['ticker'],'metric_code':rr['metric_code'],'pdf_figure_reviewed':'YES',
   'pdf_qtd_snapshot_scope_reviewed':'YES','raw_basis_in_original_feed':'NOT_VERIFIED',
   'raw_source_document_or_api_revision':'NOT_VERIFIED','raw_first_publication_timestamp':'NOT_VERIFIED',
   'raw_data_retrieval_timestamp_and_snapshot':'NOT_VERIFIED','first_usable_exchange_session':'NOT_VERIFIED',
   'reviewer':'','review_date':'','source_record_hash_or_id':'','evidence_link_or_path':'',
   'status':'CANNOT_PROMOTE_TO_PIT'})

 perbank=[]
 for ticker in sorted({r['ticker'] for r in raw}):
  rb=[x for x in raw if x['ticker']==ticker]
  periods=[x for x in reg if x['ticker']==ticker]
  perbank.append({'ticker':ticker,'bank_quarters':len(periods),
   'bank_quarters_with_official_publication_date':sum(bool(x['publication_date_evidence']) for x in periods),
   'fundamental_raw_rows':len(rb),
   'rows_with_date_metadata':sum(bool(x['publication_date_evidence']) for x in rb),
   'document_reference_values_checked':sum(x['ticker']==ticker for x in checked),
   'raw_feed_verified_for_pit':0,'pit_eligible_rows':0})

 summary={
  'stage':'STAGE4_SOURCE_FIGURE_AUDIT','evidence_review_date':'2026-11-25',
  'bank_quarters':56,'bank_quarters_with_publication_date':31,'undated_bank_quarters':25,
  'raw_rows':2016,'rows_with_publication_date_metadata':1116,
  'reconciliation_observations':94,
  'external_document_figures_checked':len(checked),
  'document_figures_matching_raw_numeric':len(checked),
  'review_observations_not_advanced_to_figure_check':len(review)-len(checked),
  'internal_accounting_controls_passed':len(controls),
  'raw_feed_report_basis_provenance_verified':0,'raw_values_verified_for_pit':0,
  'first_usable_session_verified_for_13_candidates':0,'pit_eligible_rows':0,
  'pit_status':'BLOCKED',
  'critical_note':'Figure-level numeric check of 13 PDF values is not a verification of VNStock raw-source provenance, point-in-time data availability, or fitness for backtest.'
 }

 out.mkdir(parents=True,exist_ok=True)
 write_csv(out/'document_figure_to_raw_audit_stage4.csv',sorted(checked,key=lambda x:(x['ticker'],x['observation_id'])),list(checked[0]))
 write_csv(out/'financial_value_reconciliation_stage4.csv',full_review,list(full_review[0]))
 write_csv(out/'fundamental_research_stage4_EXPLORATORY_ONLY.csv',annotated,list(annotated[0]))
 write_csv(out/'internal_accounting_controls_stage4.csv',controls,list(controls[0]))
 write_csv(out/'review_raw_source_provenance_13_candidates.csv',audit_queue,list(audit_queue[0]))
 write_csv(out/'unresolved_reconciliation_queue_stage4.csv',[x for x in full_review if x['stage4_pdf_figure_checked']=='False'],list(full_review[0]))
 write_csv(out/'coverage_by_bank_stage4.csv',perbank,list(perbank[0]))
 summary['inputs_sha256']={key:sha256(p) for key,p in paths.items()}
 (out/'execution_summary_stage4.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
 hashes={p.name:sha256(p) for p in sorted(out.glob('*')) if p.is_file() and p.name!='OUTPUT_SHA256.json'}
 (out/'OUTPUT_SHA256.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
 print(json.dumps({k:summary[k] for k in ['external_document_figures_checked','document_figures_matching_raw_numeric','review_observations_not_advanced_to_figure_check','internal_accounting_controls_passed','raw_values_verified_for_pit','pit_eligible_rows','pit_status']},indent=2))
 return summary

if __name__=='__main__':
 execute()
