"""Build conservative Stage 3 from Stage 2 immutable snapshot.
Only source-backed disclosure dates are added; NO PIT auto-eligibility.
"""
from __future__ import annotations
import csv, json, collections, datetime, pathlib, hashlib
BASE = pathlib.Path(__file__).parent
S2=BASE/'stage2_snapshot'
OUT=BASE
OUT.mkdir(exist_ok=True)
TCB='https://techcombank.com/nha-dau-tu/thong-tin-tai-chinh/bao-cao-tai-chinh-vas'
# Official IR search results are intentionally retained as observed evidence URLs (not guessed article slugs).
CTG_Q1='https://investor.vietinbank.vn/vi/tim-kiem?category=100644&category=114328&category=36060&category=36063&category=36066&category=36151&category=36163&category=471001&category=53046&category=53048&category=53050&category=53053&category=55795&category=95949&delta=60&start=34'
CTG_Q2='https://investor.vietinbank.vn/vi/tim-kiem?category=100644&category=116437&category=116441&category=116445&category=116457&category=36060&category=36066&category=36135&category=36151&category=36171&category=53046&category=53050&category=53053&category=55800&category=95348&category=95352&category=95953&delta=40&start=52'
CTG_Q3='https://investor.vietinbank.vn/vi/w/cong-bo-thong-tin-bctc-rieng-le-hop-nhat-quy-iii/2026-va-giai-trinh-bien-dong-loi-nhuan?p_l_back_url=%2Fvi%2Ftim-kiem%3Fcategory%3D159075%26category%3D36060%26category%3D36063%26category%3D36069%26category%3D36135%26category%3D36147%26category%3D36155%26category%3D36171%26category%3D471001%26category%3D53046%26category%3D53049%26category%3D53053%26category%3D55795%26delta%3D60%26start%3D33&p_l_back_url_title=T%C3%ACm+ki%E1%BA%BFm'
# Dates were read from bank official public investor-relations entries on 2026-11-21.
# TCB Q4 initial FY reports are tracked as *candidates*, NOT proof of a distinct quarterly filing.
CONFIRMED = [
 ('TCB','2025-Q1','2025-04-21',TCB,'OFFICIAL_BANK_IR_RELEASE_DATE','BCTC 3 thang 2025 - phat hanh 21/04/2025',''),
 ('TCB','2025-Q2','2025-07-21',TCB,'OFFICIAL_BANK_IR_RELEASE_DATE','BCTC 6 thang 2025 - phat hanh 21/07/2025',''),
 ('TCB','2026-Q1','2026-04-21',TCB,'OFFICIAL_BANK_IR_RELEASE_DATE','BCTC 3 thang 2026 - phat hanh 21/04/2026',''),
 ('TCB','2026-Q2','2026-07-21',TCB,'OFFICIAL_BANK_IR_RELEASE_DATE','BCTC 6 thang 2026 - phat hanh 21/07/2026',''),
 ('TCB','2026-Q3','2026-10-20',TCB,'OFFICIAL_BANK_IR_RELEASE_DATE','BCTC 9 thang 2026 - phat hanh 20/10/2026',''),
 ('CTG','2026-Q1','2026-04-28',CTG_Q1,'OFFICIAL_BANK_IR_DISCLOSURE_DATE','CBTT BCTC quy I/2026 - bai viet ngay 28/04/2026 18:25','18:25 (website display; timezone not independently checked)'),
 ('CTG','2026-Q2','2026-07-30',CTG_Q2,'OFFICIAL_BANK_IR_DISCLOSURE_DATE','CBTT BCTC quy II/2026 - bai viet ngay 30/07/2026 18:35','18:35 (website display; timezone not independently checked)'),
 ('CTG','2026-Q3','2026-10-30',CTG_Q3,'OFFICIAL_BANK_IR_DISCLOSURE_DATE','CBTT BCTC quy III/2026 - bai viet ngay 30/10/2026 18:17','18:17 (website display; timezone not independently checked)'),
]
YEAR_END_CANDIDATES=[
 ('TCB','2024-Q4','2025-01-20',TCB,'First release of FY 2024 BCTC; check Q4 period alignment before upgrading'),
 ('TCB','2025-Q4','2026-01-20',TCB,'First release of FY 2025 BCTC; not the audited report 16/03/2026; check Q4 alignment before upgrading'),
]
def read(name):
 with (S2/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def dump(name,rows,fields=None):
 if not rows:return
 if fields is None: fields=list(rows[0])
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
reg=read('financial_disclosure_evidence_register_stage2.csv')
assert len(reg)==56 and len({(r['ticker'],r['fiscal_period']) for r in reg})==56
assert sum(bool(r['publication_date_evidence']) for r in reg)==23
original_register={ (r['ticker'],r['fiscal_period']): dict(r) for r in reg }
bykey={(r['ticker'],r['fiscal_period']):r for r in reg}
updates=[]
for ticker,period,date,url,level,note,time in CONFIRMED:
 r=bykey[(ticker,period)]
 assert not r['publication_date_evidence'],f'Do not overwrite existing evidence: {ticker} {period}'
 r.update(publication_date_evidence=date,date_evidence_level=level,source_url=url,
          source_kind='OFFICIAL_BANK_IR_PAGE',report_basis_supported='BOTH_REPORT_TYPES_DISCLOSED',
          evidence_summary=note,source_review_status='OFFICIAL_DATE_RECORDED',
          source_verified_for_filing_date='True',official_date_recorded='True',
          disclosure_date_event_type='BCTC_DISCLOSURE',
          official_publication_time_text=time,independent_exchange_session_status='NOT_INDEPENDENTLY_VERIFIED',
          independent_exchange_session_evidence='',model_first_session_conservative='',
          pit_release_status='BLOCKED_SOURCE_VALUES_UNVERIFIED')
 # No calendar/session or numeric data approval from a disclosure-date update.
 for f in ['source_verified_for_values','value_verified','point_in_time_eligible','pit_eligible','calendar_exchange_verified']:
  r[f]='False'
 r['research_note']=('Stage 3: official disclosure/release date only. Timezone/first trade session'
                     ' and numerical report-basis reconciliation pending. NOT PIT eligible.')
 updates.append({'ticker':ticker,'fiscal_period':period,'publication_date_evidence':date,
                 'source_url':url,'date_evidence_level':level,'evidence_summary':note,
                 'evidence_checked_on':'2026-11-21','pit_eligibility':'BLOCKED'})
assert len(updates)==8
assert sum(bool(r['publication_date_evidence']) for r in reg)==31
assert all(original_register[k]==r for k,r in bykey.items() if k not in {(u['ticker'],u['fiscal_period']) for u in updates})
# Extra standalone candidates don't change the 56-row decision register.
candidates=[dict(ticker=x[0],fiscal_period=x[1],candidate_first_fy_release_date=x[2],source_url=x[3],
                 status='PENDING_QUARTER_END_BASIS_AND_FILING_ALIGNMENT',reason=x[4]) for x in YEAR_END_CANDIDATES]
meta=read('fundamental_research_metadata_stage2.csv');assert len(meta)==2016
assert len({(r['ticker'],r['fiscal_period'],r['statement_type'],r['item_code']) for r in meta})==2016
updatedkeys={(u['ticker'],u['fiscal_period']) for u in updates}
for row in meta:
 r=bykey[(row['ticker'],row['fiscal_period'])]
 for f in ['publication_date_evidence','source_url','date_evidence_level','independent_exchange_session_status',
           'independent_exchange_session_evidence','model_first_session_conservative','pit_release_status']:
  row[f]=r[f]
 row['available_date']='';row['announce_date']='';row['available_date_verified']='False'
 row['value_verified']='False';row['pit_eligible']='False';row['availability_status']='UNVERIFIED'
 row['metadata_stage']='DISCLOSURE_STAGE3_EXPLORATORY_NO_PIT_PROMOTION'
# Data integrity assertions
assert sum(bool(r['publication_date_evidence']) for r in meta)==31*36
assert sum(bool(r['publication_date_evidence']) for r in meta)==1116
assert all(not r['available_date'] and r['value_verified']=='False' and r['pit_eligible']=='False' for r in meta)
assert all(sum(r['ticker']==t and r['fiscal_period']==p for r in meta)==36 for t,p in bykey)
coverage=[]
for ticker in sorted({r['ticker'] for r in reg}):
 rows=[r for r in reg if r['ticker']==ticker]; dated=sum(bool(r['publication_date_evidence']) for r in rows)
 coverage.append(dict(ticker=ticker,bank_quarters=len(rows),dated=dated,undated=len(rows)-dated,
                      independently_observed_session=sum(r['independent_exchange_session_status']=='CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER' for r in rows),
                      raw_rows_dated=dated*36))
review=read('financial_value_reconciliation_review_stage2.csv')
assert len(review)==94
triage=[]
for r in review:
 direct=r['alignment_status']=='DIRECT_MATCH' and r['v7_disposition']=='DIRECT_MATCH_RETAIN'
 priority='P1_OFFICIAL_DIRECT_MATCH_NEEDS_BASIS_VALIDATION' if direct else ('P2_CONSOLIDATED_REVIEW' if r['basis_compatible_for_raw_comparison']=='CANDIDATE_YES' else 'P3_UNMAPPED_BASIS_OR_HISTORY')
 triage.append(dict(observation_id=r['observation_id'],ticker=r['ticker'],fiscal_period=r['period'],
   report_basis=r['report_basis'],metric_code=r['metric_code'],statement_type=r['fundamental_statement_type'],
   item_code=r['fundamental_item_code'],official_value_vnd_million=r['official_value_vnd_million'],
   raw_value_vnd_million=r['raw_value_vnd_million'],alignment_status=r['alignment_status'],
   mapping_status=r['mapping_status'],comparison_status=r['basis_compatible_for_raw_comparison'],
   priority=priority,pit_source_value_verified='False',official_source_url=r['official_source_url'],
   review_next_step='Match source PDF value, unit, reporting basis, period scope, raw item code and raw-source provenance before any promotion'))
triage.sort(key=lambda x: (x['priority'],x['ticker'],x['metric_code']))
pending=[dict(ticker=r['ticker'],fiscal_period=r['fiscal_period'],fiscal_period_end=r['fiscal_period_end'],
              priority=('P1_2026_Q3' if r['fiscal_period']=='2026-Q3' else 'P2_FIND_PRIMARY_IR'),
              status='PENDING_PRIMARY_FILING_DATE',next_action='Find bank IR/exchange primary timestamp for first quarterly report',
              avoid='Do not substitute a later audited report or community timestamp') for r in reg if not r['publication_date_evidence']]
# Compose strict summary as measured from output rows rather than assumed.
summary={'bank_quarters':len(reg),'dated_original_stage2':23,'dated_stage3':31,'new_dated_stage3':8,
         'remaining_undated':len(pending),'year_end_fy_first_release_candidates_not_promoted':len(candidates),
         'independent_trading_sessions_validated_for_2026_11_02':2,
         'raw_rows':len(meta),'raw_rows_dated_stage3':sum(bool(r['publication_date_evidence']) for r in meta),
         'raw_value_verified_for_pit':0,'value_review_observations_retained':len(review),
         'direct_match_reconciliation_candidates_not_pit_promoted':sum(x['alignment_status']=='DIRECT_MATCH' for x in triage),
         'pit_eligible_rows':0,'pit_status':'BLOCKED','evidence_date_reviewed':'2026-11-21'}
dump('financial_disclosure_evidence_register_stage3.csv',reg)
dump('fundamental_research_metadata_stage3.csv',meta)
dump('new_official_evidence_stage3.csv',updates)
dump('year_end_release_candidates_NOT_PROMOTED.csv',candidates)
dump('coverage_by_bank_stage3.csv',coverage)
dump('remaining_disclosure_review_queue_stage3.csv',pending)
dump('financial_value_reconciliation_TRIAGE_stage3.csv',triage)
dump('financial_value_reconciliation_review_stage2_UNCHANGED.csv',review)
(OUT/'execution_summary_stage3.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'source_file_sha256.txt').write_text('\n'.join(f'{hashlib.sha256((S2/name).read_bytes()).hexdigest()}  {name}' for name in ['financial_disclosure_evidence_register_stage2.csv','fundamental_research_metadata_stage2.csv','financial_value_reconciliation_review_stage2.csv'])+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
