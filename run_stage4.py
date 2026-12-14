"""NCKH Stage 4A: P1 source reconciliation, independent observed sessions, strict no-PIT gate.
Python 3.10+. CSV audit uses stdlib; default Parquet integration requires pandas + pyarrow.
Evidence is a reviewed snapshot (2026-11-29), not live scraping or certification of VNStock vintage.
"""
import argparse, csv, hashlib, json, re, tempfile, os, shutil
from pathlib import Path
from datetime import datetime, date
from decimal import Decimal, InvalidOperation

KEY = ('ticker','fiscal_period','statement_type','item_code')
RAW = (*KEY,'item_name','value','unit','source')
BKEY = KEY[:2]
TCB = 'https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-consolidated-financial-statements-3q25-searchable.pdf'
BID = 'https://bidv.com.vn/wps/wcm/connect/cae857f2-e486-446c-8313-3b43bbffe158/bctchngiuaniendoq3.pdf?CACHEID=ROOTWORKSPACE-cae857f2-e486-446c-8313-3b43bbffe158-pEV0SUT&MOD=AJPERES'
# Independent reading of source: observation ID, bank, metric, statement, item, printed page, VND million.
EVIDENCE = [
 ('FSV4-020','TCB','total_assets','balance','BS_TOTAL_ASSETS',3,1129570458),
 ('FSV4-021','TCB','total_liabilities','balance','BS_TOTAL_LIABILITIES',4,950139865),
 ('FSV4-022','TCB','total_equity','balance','BS_EQUITY',4,179430593),
 ('FSV4-023','TCB','total_liabilities_and_equity','balance','BS_TOTAL_LIABILITIES_AND_EQUITY',4,1129570458),
 ('FSV4-028','TCB','net_interest_income','income','IS_NET_INTEREST_INCOME',6,9924643),
 ('FSV4-036','TCB','profit_after_tax','income','IS_NET_PROFIT_AFTER_TAX',6,6613525),
 ('FSV4-044','TCB','parent_profit','income','IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY',6,6419344),
 ('FSV4-068','BID','total_assets','balance','BS_TOTAL_ASSETS',1,3071970196),
 ('FSV4-069','BID','total_equity','balance','BS_EQUITY',2,167986701),
 ('FSV4-070','BID','total_liabilities_and_equity','balance','BS_TOTAL_LIABILITIES_AND_EQUITY',2,3071970196),
 ('FSV4-075','BID','net_interest_income','income','IS_NET_INTEREST_INCOME',4,15172618),
 ('FSV4-083','BID','profit_after_tax','income','IS_NET_PROFIT_AFTER_TAX',4,6086910),
 ('FSV4-091','BID','parent_profit','income','IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY',4,5952964),
]
SESSIONS = [
 ('BID','2025-10-30','2025-10-31',38000,37400,2380014,'https://web.stockbiz.vn/Stocks/BID/LookupQuote.aspx?Date=25%2F11%2F2025'),
 ('TCB','2025-10-21','2025-10-22',38100,38000,23881800,'https://web.stockbiz.vn/Stocks/tcb/LookupQuote.aspx?Date=31%2F10%2F2025'),
]
CONFIRMED = 'CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER'
NAMES = {'meta':'fundamental_research_metadata_stage3.csv','reg':'financial_disclosure_evidence_register_stage3.csv','triage':'financial_value_reconciliation_TRIAGE_stage3.csv','review':'financial_value_reconciliation_review_stage2_UNCHANGED.csv'}

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        d=csv.DictReader(f); require(d.fieldnames and len(set(d.fieldnames))==len(d.fieldnames),f'Invalid CSV header: {p}')
        rows=list(d); require(all(None not in r and None not in r.values() for r in rows),f'Malformed CSV: {p}'); return rows

def write(p,rows):
    require(bool(rows),f'Empty output: {p}')
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def index(rows,cols):
    result={}
    for r in rows:
        k=tuple(r[c] for c in cols); require(all(k),f'Blank key: {k}'); require(k not in result,f'Duplicate key: {k}'); result[k]=r
    return result

def num(v):
    x=Decimal(str(v)); require(x.is_finite(),'Nonfinite numeric value'); return x

def is_false(v): return str(v).strip().lower()=='false'
def normalized_period(p):
    require(re.fullmatch(r'\d{4}-?Q[1-4]',p) is not None,f'Bad period: {p}'); return p[:4]+'-'+p[-2:]

def compare_raw(raw, meta):
    a=index(raw,KEY); b=index(meta,KEY); require(a.keys()==b.keys(),'Raw/metadata key mismatch')
    for k,r in a.items():
        s=b[k]
        for c in RAW:
            same=num(r[c])==num(s[c]) if c=='value' else str(r[c])==str(s[c])
            require(same,f'Raw/metadata mismatch: {k} {c}')
    return len(a)

def execute(stage3, source, output, csv_only=False):
    stage3=Path(stage3).resolve(); output=Path(output).resolve(); source=Path(source).resolve() if source else None
    paths={k:stage3/v for k,v in NAMES.items()}
    if not csv_only: require(source is not None and source.is_file(),'Provide --source original Parquet')
    if source is not None: require(source.is_file(),'Source file does not exist')
    inputs=list(paths.values())+([source] if source else [])
    require(not output.exists(),'Output already exists; use a new directory')
    require(all(output!=p and output not in p.parents for p in inputs),'Output overlaps input')
    before={str(p):sha(p) for p in inputs}
    meta,reg,triage,review=(read(paths[k]) for k in ('meta','reg','triage','review'))
    mi=index(meta,KEY); ri=index(reg,BKEY); ti=index(triage,('observation_id',)); vi=index(review,('observation_id',))
    require(len(mi)==2016 and len(ri)==56 and len(ti)==len(vi)==94 and ti.keys()==vi.keys(),'Unexpected Stage 3 snapshot size/keys')
    require({k[:2] for k in mi}==ri.keys(),'Bank-quarter coverage mismatch')
    require(all(sum(k[:2]==b for k in mi)==36 for b in ri),'Expected 36 metrics per bank-quarter')
    require(sum(bool(r['publication_date_evidence']) for r in reg)==31,'Unexpected dated quarters')
    for r in reg:
        require(is_false(r['pit_eligible']) and is_false(r['value_verified']) and is_false(r['point_in_time_eligible']),'Unsafe register')
    for k,r in mi.items():
        require(r['publication_date_evidence']==ri[k[:2]]['publication_date_evidence'],'Disclosure mismatch')
        require(not r['available_date'] and not r['announce_date'] and all(is_false(r[c]) for c in ('pit_eligible','value_verified','available_date_verified')),'Unsafe Stage 3 metadata')
    require(sum(bool(r['publication_date_evidence']) for r in meta)==1116,'Unexpected dated rows')
    require(all(is_false(r['pit_source_value_verified']) for r in triage),'Unsafe triage')
    require({(r['observation_id'],) for r in triage if r['alignment_status']=='DIRECT_MATCH'}=={(e[0],) for e in EVIDENCE},'P1 IDs differ')
    raw_df=None
    if not csv_only:
        import pandas as pd
        try: import pyarrow
        except ImportError as e: raise RuntimeError('Install pandas pyarrow; or use --csv-only explicitly') from e
        require(source.suffix.lower()=='.parquet','Source must be original Parquet')
        raw_df=pd.read_parquet(source,engine='pyarrow'); compare_raw(raw_df.to_dict('records'),meta)
    checked=[]; matched={}
    for oid,bank,metric,statement,item,page,amount in EVIDENCE:
        t=ti[(oid,)]; v=vi[(oid,)]; k=(bank,'2025-Q3',statement,item); r=mi[k]
        scope='AS_OF_2025-09-30' if statement=='balance' else 'Q3_STANDALONE_2025'
        require((t['ticker'],normalized_period(t['fiscal_period']),t['statement_type'],t['item_code'])==k and t['metric_code']==metric,'Triage mapping mismatch '+oid)
        require(v['ticker']==bank and normalized_period(v['period'])==k[1] and v['fundamental_item_code']==item and v['fundamental_statement_type']==statement and v['metric_code']==metric,'Review mapping mismatch '+oid)
        require(t['report_basis']==v['report_basis']=='CONSOLIDATED' and v['period_scope']==scope and v['official_unit']=='VND_MILLION' and int(v['official_printed_page'])==page,'Source scope/unit/page mismatch '+oid)
        require(t['mapping_status']=='MAPPED' and t['comparison_status']=='CANDIDATE_YES' and v['alignment_status']=='DIRECT_MATCH' and v['v7_disposition']=='DIRECT_MATCH_RETAIN','Review not eligible for P1 '+oid)
        require(r['unit']=='VNĐ','Raw unit mismatch '+oid)
        actual=num(r['value'])/Decimal(1000000)
        require(actual==num(amount)==num(t['raw_value_vnd_million'])==num(t['official_value_vnd_million'])==num(v['official_value_vnd_million'])==num(v['raw_value_vnd_million']),'Numeric mismatch '+oid)
        require(k not in matched,'Duplicate matched raw key')
        item_e=dict(observation_id=oid,ticker=bank,fiscal_period=k[1],statement_type=statement,item_code=item,metric_code=metric,official_value_vnd_million=amount,raw_value_vnd_million=str(actual),difference_vnd_million='0',official_report_basis='CONSOLIDATED',official_period_scope=scope,official_unit='VND_MILLION',official_printed_page=page,source_url=TCB if bank=='TCB' else BID,evidence_mode='PDF_PAGE_VISUAL_AND_TEXT' if bank=='TCB' else 'OFFICIAL_PDF_EXTRACTED_TEXT_ONLY',reviewed_on='2026-11-29',raw_source=r['source'],raw_basis_status='CONSOLIDATED_VALUE_MATCH_NOT_EXPLICIT_PROVIDER_METADATA',raw_vintage_status='UNVERIFIED',raw_parquet_checked=not csv_only,source_numeric_match=True,pit_source_value_verified=False,pit_eligible=False)
        checked.append(item_e); matched[k]=item_e
    session_rows=[]; sess={}
    for bank,release,session,op,cl,volume,url in SESSIONS:
        k=(bank,'2025-Q3'); r=ri[k]; require(r['publication_date_evidence']==release and r['model_first_session_conservative']==session,'Session candidate differs')
        require(date.fromisoformat(session)>date.fromisoformat(release) and volume>0,'Invalid observed trade')
        e=dict(ticker=bank,fiscal_period=k[1],publication_date=release,observed_trade_date=session,open_vnd=op,close_vnd=cl,volume=volume,source_url=url,source_provider='Stockbiz',status=CONFIRMED,reviewed_on='2026-11-29',full_calendar_verified=False,pit_availability_verified=False)
        session_rows.append(e); sess[k]=e
    new_reg=[]
    for r in reg:
        e=sess.get(tuple(r[c] for c in BKEY)); n=dict(r)
        n.update(stage4_observed_trade_date=e['observed_trade_date'] if e else '',stage4_observed_trade_source=e['source_url'] if e else '',stage4_observed_trade_status=CONFIRMED if e else r['independent_exchange_session_status'],stage4_full_calendar_verified=False)
        new_reg.append(n)
    new_meta=[]
    for r in meta:
        k=tuple(r[c] for c in KEY); e=matched.get(k); s=sess.get(k[:2]); n=dict(r)
        n.update(stage4_source_numeric_match=bool(e),stage4_observation_id=e['observation_id'] if e else '',stage4_value_source_url=e['source_url'] if e else '',stage4_evidence_mode=e['evidence_mode'] if e else '',stage4_official_scope=e['official_period_scope'] if e else '',stage4_raw_basis_status=e['raw_basis_status'] if e else 'UNVERIFIED',stage4_raw_vintage_verified=False,stage4_observed_trade_date=s['observed_trade_date'] if s else '',stage4_observed_trade_source=s['source_url'] if s else '',stage4_parquet_crosschecked=not csv_only,metadata_stage='STAGE4A_EXPLORATORY_NO_PIT_PROMOTION')
        new_meta.append(n)
    updated_triage=[]
    for r in triage:
        e=next((x for x in checked if x['observation_id']==r['observation_id']),None)
        updated_triage.append(dict(r,stage4_status='SOURCE_NUMERIC_MATCH_VINTAGE_PENDING' if e else 'PENDING_REVIEW',stage4_source_url=e['source_url'] if e else '',stage4_pit_eligible=False))
    require(compare_raw(new_meta,meta)==2016,'Output raw fields changed')
    require(all(is_false(r['pit_eligible']) and not r['available_date'] for r in new_meta),'PIT gate violated')
    summary=dict(stage='4A_P1',raw_rows=len(meta),dated_bank_quarters=31,remaining_undated=25,dated_rows=1116,source_numeric_matches=len(checked),visual_pdf_matches=sum(e['evidence_mode']=='PDF_PAGE_VISUAL_AND_TEXT' for e in checked),text_only_pdf_matches=sum(e['evidence_mode']=='OFFICIAL_PDF_EXTRACTED_TEXT_ONLY' for e in checked),reconciliation_observations=len(triage),remaining_reconciliation_observations=len(triage)-len(checked),independently_observed_trade_bank_quarters=sum(r['stage4_observed_trade_status']==CONFIRMED for r in new_reg),new_observed_trade_bank_quarters=len(sess),parquet_integration='NOT_RUN_CSV_ONLY' if csv_only else 'PASS',raw_vintage_verified_rows=0,pit_eligible_rows=0,pit_status='BLOCKED',source_sha256=before,notes='Numeric matches do not establish provider report basis, original vintage, full calendar or PIT availability. Evidence snapshot, not live retrieval.')
    output.parent.mkdir(parents=True,exist_ok=True); tmp=Path(tempfile.mkdtemp(prefix='.stage4_',dir=output.parent))
    try:
        for name,rows in [('p1_source_value_evidence_stage4.csv',checked),('independent_trade_evidence_stage4.csv',session_rows),('disclosure_register_stage4.csv',new_reg),('fundamental_metadata_stage4_EXPLORATORY.csv',new_meta),('reconciliation_triage_stage4.csv',updated_triage)]: write(tmp/name,rows)
        if raw_df is not None:
            import pandas as pd
            # Start from raw Parquet; keep pre-existing raw fields; add audit columns and block availability.
            frame=raw_df.copy(); lookup=index(new_meta,KEY)
            ordered=[lookup[tuple(str(row[c]) for c in KEY)] for row in frame.to_dict('records')]
            fields=[c for c in new_meta[0] if c.startswith('stage4_')]+['publication_date_evidence','source_url','date_evidence_level','independent_exchange_session_status','independent_exchange_session_evidence','model_first_session_conservative','pit_release_status','metadata_stage']
            for c in fields:
                if c in frame: frame['raw_before_stage4_'+c]=frame[c]
                frame[c]=[r[c] for r in ordered]
            for c in ('available_date','announce_date','availability_status','available_date_verified','availability_date_verified','value_verified','raw_metric_verified','pit_eligible','point_in_time_eligible','raw_value_source_verified_for_pit'):
                if c in frame: frame['raw_before_stage4_'+c]=frame[c]
                frame[c]=pd.NaT if c in ('available_date','announce_date') else ('UNVERIFIED' if c=='availability_status' else False)
            fn=tmp/'fundamental_stage4_EXPLORATORY_ONLY.parquet'; frame.to_parquet(fn,index=False,engine='pyarrow'); back=pd.read_parquet(fn,engine='pyarrow')
            compare_raw(back.to_dict('records'),meta)
            require(not back.pit_eligible.any() and back.available_date.isna().all() and back.stage4_source_numeric_match.sum()==13,'Parquet readback gate failed')
        require(all(sha(Path(p))==h for p,h in before.items()),'Input changed during execution')
        (tmp/'execution_summary_stage4.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        require(not output.exists(),'Output appeared during execution'); os.rename(tmp,output)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)
    print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},ensure_ascii=False,indent=2)); print('OUTPUT:',output)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage3-dir',required=True); p.add_argument('--source'); p.add_argument('--output-dir'); p.add_argument('--csv-only',action='store_true',help='Explicitly skip Parquet integration; no Parquet output')
    a=p.parse_args(); out=a.output_dir or str(Path('outputs/quality')/('disclosure_stage4_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    execute(a.stage3_dir,a.source,out,a.csv_only)
if __name__=='__main__': main()
