"""NCKH Stage 4 all-in-one: A/B reproducible evidence + C/D review queues.
Python 3.10+. Run once from project root:  .venv/Scripts/python.exe run_nckh_stage4_all.py
No live evidence retrieval. No PIT promotion. Stage 3 and original Parquet stay immutable.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import sys

def _stage4a():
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

    return execute

def _stage4b():
    """Stage 4B: reproducible accounting reconciliation, NOT PIT approval.
    Default checks original parquet and Stage 4A parquet; --csv-only is an explicit dry audit.
    Evidence snapshot manually reviewed 2026-11-29, not live retrieval.
    """
    import argparse,csv,json,hashlib,tempfile,os,shutil
    from pathlib import Path
    from datetime import datetime
    from decimal import Decimal
    from collections import Counter
    KEY=('ticker','fiscal_period','statement_type','item_code')
    RAW=(*KEY,'item_name','value','unit','source')
    TCB='https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-consolidated-financial-statements-3q25-searchable.pdf'
    BID='https://financialfilings.com/filings/ngan-hang-thuong-mai-co-phan-au-tu-va-phat-trien-viet-nam/interim-quarterly-report/2025/66410108/'
    # ID, bank, metric, statement, item, scope, published value (million VND), method
    E=[
    ('FSV4-025','TCB','net_customer_loans','balance','BS_LOANS_TO_CUSTOMERS','AS_OF_2025-09-30',756078003,'NET_LOANS'),
    ('FSV4-030','TCB','net_interest_income','income','IS_NET_INTEREST_INCOME','YTD_9M_2025',27367112,'YTD_SUM'),
    ('FSV4-038','TCB','profit_after_tax','income','IS_NET_PROFIT_AFTER_TAX','YTD_9M_2025',18974646,'YTD_SUM'),
    ('FSV4-040','TCB','non_controlling_interests','income','IS_MINORITY_INTEREST','Q3_STANDALONE_2025',-194181,'SIGN'),
    ('FSV4-042','TCB','non_controlling_interests','income','IS_MINORITY_INTEREST','YTD_9M_2025',-359978,'YTD_SIGN'),
    ('FSV4-046','TCB','parent_profit','income','IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY','YTD_9M_2025',18614668,'YTD_SUM'),
    ('FSV4-072','BID','net_customer_loans','balance','BS_LOANS_TO_CUSTOMERS','AS_OF_2025-09-30',2197470752,'NET_LOANS'),
    ('FSV4-077','BID','net_interest_income','income','IS_NET_INTEREST_INCOME','YTD_9M_2025',44109933,'YTD_SUM'),
    ('FSV4-085','BID','profit_after_tax','income','IS_NET_PROFIT_AFTER_TAX','YTD_9M_2025',18940359,'YTD_SUM'),
    ('FSV4-087','BID','non_controlling_interests','income','IS_MINORITY_INTEREST','Q3_STANDALONE_2025',-133946,'SIGN'),
    ('FSV4-089','BID','non_controlling_interests','income','IS_MINORITY_INTEREST','YTD_9M_2025',-392021,'YTD_SIGN'),
    ('FSV4-093','BID','parent_profit','income','IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY','YTD_9M_2025',18548338,'YTD_SUM')]
    LOANS={'BID':(2237119279,39648527),'TCB':(766709929,10631926)}
    def req(x,msg):
        if not x: raise ValueError(msg)
    def read(p):
        with p.open(encoding='utf-8-sig',newline='') as f:
            r=csv.DictReader(f); req(r.fieldnames and len(r.fieldnames)==len(set(r.fieldnames)),f'Invalid headers: {p}'); rows=list(r)
            req(all(None not in x and None not in x.values() for x in rows),f'Malformed CSV: {p}'); return rows
    def write(p,rows):
        with p.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def idx(rows,cols):
        d={}
        for r in rows:
            k=tuple(r[c] for c in cols);req(all(k) and k not in d,f'Duplicate/blank key: {k}');d[k]=r
        return d
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    def num(x):
        d=Decimal(str(x));req(d.is_finite(),'Nonfinite value');return d
    def false(x): return str(x).strip().lower()=='false'
    def period(p): return p.replace('-','')
    def compare(a,b):
        x,y=idx(a,KEY),idx(b,KEY); req(x.keys()==y.keys(),'Raw keys differ')
        for k in x:
            for c in RAW:
                req(num(x[k][c])==num(y[k][c]) if c=='value' else str(x[k][c])==str(y[k][c]),f'Raw mismatch {k} {c}')
    def execute(stage4a,stage3,source,out,csv_only=False):
        a,b,o=map(lambda p:Path(p).resolve(),(stage4a,stage3,out)); s=Path(source).resolve() if source else None
        names=['execution_summary_stage4.json','fundamental_metadata_stage4_EXPLORATORY.csv','reconciliation_triage_stage4.csv','p1_source_value_evidence_stage4.csv','disclosure_register_stage4.csv']
        paths=[a/n for n in names]+[b/'financial_value_reconciliation_review_stage2_UNCHANGED.csv',b/'fundamental_research_metadata_stage3.csv',b/'financial_value_reconciliation_TRIAGE_stage3.csv',b/'financial_disclosure_evidence_register_stage3.csv']
        if not csv_only:
            req(s is not None and s.suffix.lower()=='.parquet','Provide original --source Parquet'); paths += [s,a/'fundamental_stage4_EXPLORATORY_ONLY.parquet']
        req(not o.exists() and all(o!=p and o not in p.parents for p in paths),'Unsafe/existing output')
        hashes={str(p):sha(p) for p in paths}; summary=json.loads(paths[0].read_text(encoding='utf8'))
        req(summary['stage']=='4A_P1' and summary['source_numeric_matches']==13 and summary['pit_status']=='BLOCKED' and summary['pit_eligible_rows']==0,'Invalid Stage 4A summary')
        if not csv_only: req(summary['parquet_integration']=='PASS','Stage 4A Parquet integration not passed')
        oldhash={k.replace('\\','/').split('/')[-1]:v for k,v in summary['source_sha256'].items()}
        for p in paths[5:9]+([s] if not csv_only else []): req(oldhash.get(p.name)==hashes[str(p)],f'Stage 4A source hash differs: {p.name}')
        meta,tri,p1,reg,review,oldmeta,oldtri,oldreg=(read(p) for p in paths[1:9]); compare(meta,oldmeta)
        mi,ti,vi=idx(meta,KEY),idx(tri,('observation_id',)),idx(review,('observation_id',))
        req(len(mi)==2016 and len(ti)==len(vi)==94 and ti.keys()==vi.keys() and len(idx(reg,KEY[:2]))==56,'Unexpected snapshot')
        req(all(false(r['pit_eligible']) and false(r['value_verified']) and false(r['available_date_verified']) and not r['available_date'] and not r['announce_date'] for r in meta),'Unsafe PIT metadata')
        req(all(false(r['stage4_pit_eligible']) and false(r['pit_source_value_verified']) for r in tri),'Unsafe triage')
        req(all(false(r['pit_eligible']) and false(r['value_verified']) for r in reg),'Unsafe disclosure register')
        req({r['observation_id'] for r in p1}=={r['observation_id'] for r in tri if r['stage4_status']=='SOURCE_NUMERIC_MATCH_VINTAGE_PENDING'} and len(p1)==13,'P1 mismatch')
        req({r['observation_id'] for r in tri if r['priority']=='P2_CONSOLIDATED_REVIEW'}=={x[0] for x in E},'P2 IDs mismatch')
        frame=None
        if not csv_only:
            import pandas as pd
            frame=pd.read_parquet(paths[-1],engine='pyarrow'); original=pd.read_parquet(s,engine='pyarrow'); compare(original.to_dict('records'),meta);compare(frame.to_dict('records'),meta)
            req(frame.pit_eligible.eq(False).all() and frame.available_date.isna().all(),'Unsafe Stage 4A parquet')
        evidence=[]; links=[]; lookup={}
        for oid,bank,metric,statement,item,scope,official,method in E:
            t,v=ti[(oid,)],vi[(oid,)]
            req((t['ticker'],t['metric_code'],t['statement_type'],t['item_code'],period(t['fiscal_period']),t['report_basis'])==(bank,metric,statement,item,'2025Q3','CONSOLIDATED'),'Triage mismatch '+oid)
            req((v['ticker'],v['metric_code'],v['fundamental_statement_type'],v['fundamental_item_code'],period(v['period']),v['report_basis'],v['period_scope'],v['official_unit'])==(bank,metric,statement,item,'2025Q3','CONSOLIDATED',scope,'VND_MILLION'),'Review mismatch '+oid)
            qs=['2025-Q1','2025-Q2','2025-Q3'] if scope=='YTD_9M_2025' else ['2025-Q3']; values=[]
            for q in qs:
                k=(bank,q,statement,item); r=mi[k];req(r['unit']=='VNĐ' and r['source']=='VNStock','Unexpected unit/provider '+oid);val=num(r['value'])/1000000;values.append(val);lookup.setdefault(k,[]).append(oid)
                links.append(dict(observation_id=oid,ticker=bank,fiscal_period=q,statement_type=statement,item_code=item,raw_value_vnd_million=str(val),role='AGGREGATE_COMPONENT_NOT_INDIVIDUALLY_VERIFIED' if len(qs)>1 else 'SINGLE_PERIOD_COMPARISON',pit_eligible=False))
            req([period(q) for q in qs]==v['raw_periods_required'].split(';'),'Unexpected scope periods '+oid)
            req(values==[num(x) for x in v['raw_values_vnd_million'].split(';')],'Raw component differs '+oid)
            total=sum(values); normalized=-total if method in ('SIGN','YTD_SIGN') else total
            req(total==num(t['raw_value_vnd_million'])==num(v['raw_value_vnd_million']) and num(official)==num(t['official_value_vnd_million'])==num(v['official_value_vnd_million']) and normalized==official,'Reconciliation fails '+oid)
            gross,allowance=LOANS[bank] if method=='NET_LOANS' else ('','')
            if method=='NET_LOANS':req(gross-allowance==official and statement=='balance','Net loans identity fails')
            evidence.append(dict(observation_id=oid,ticker=bank,metric_code=metric,statement_type=statement,item_code=item,scope=scope,method=method,raw_periods=';'.join(qs),raw_values_vnd_million=';'.join(map(str,values)),raw_sum_vnd_million=str(total),comparison_value_vnd_million=str(normalized),official_value_vnd_million=official,difference_vnd_million='0',gross_loans_vnd_million=gross,allowance_magnitude_vnd_million=allowance,source_url=TCB if bank=='TCB' else BID,source_mode='OFFICIAL_PDF_VISUAL' if bank=='TCB' else 'THIRD_PARTY_FILING_TRANSCRIPTION',official_printed_page=v['official_printed_page'],status='RECONCILED_NUMERIC_PROVIDER_SEMANTICS_VINTAGE_PENDING',pit_eligible=False))
        # Check profit attribution on Q3 and YTD, raw signs only as observed; no ABS normalization.
        for bank in LOANS:
            for qs in [['2025-Q3'],['2025-Q1','2025-Q2','2025-Q3']]:
                def total(item):return sum(num(mi[(bank,q,'income',item)]['value']) for q in qs)
                req(total('IS_NET_PROFIT_AFTER_TAX')-total('IS_MINORITY_INTEREST')==total('IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY'),'NCI identity fails '+bank)
        ei={e['observation_id']:e for e in evidence}
        newtri=[dict(r,stage4b_status=ei[r['observation_id']]['status'] if r['observation_id'] in ei else 'P1_RETAINED' if r['stage4_status']=='SOURCE_NUMERIC_MATCH_VINTAGE_PENDING' else 'P3_PENDING',stage4b_source_url=ei[r['observation_id']]['source_url'] if r['observation_id'] in ei else '',stage4b_pit_eligible=False) for r in tri]
        newmeta=[dict(r,stage4b_reconciliation_observation_ids=';'.join(lookup.get(tuple(r[c] for c in KEY),[])),stage4b_participates_in_reconciliation=tuple(r[c] for c in KEY) in lookup,stage4b_raw_vintage_verified=False,stage4b_pit_eligible=False) for r in meta];compare(newmeta,meta)
        p1keys={tuple(r[c] for c in KEY) for r in p1};report=dict(stage='4B_P2',raw_rows=len(meta),p1_observations_retained=13,p2_observations_reconciled=len(evidence),p2_official_pdf_visual=6,p2_third_party_filing_transcription=6,p2_ytd_sum=6,p2_sign_or_ytd_sign=4,p2_net_loans=2,observations_reconciled_total=25,remaining_p3_observations=69,p2_distinct_raw_keys_involved=len(lookup),p1_p2_distinct_raw_keys_involved=len(p1keys|lookup.keys()),raw_values_modified=0,parquet_integration='NOT_RUN_CSV_ONLY' if csv_only else 'PASS',dated_bank_quarters=31,independently_observed_trade_bank_quarters=4,raw_vintage_verified_rows=0,pit_eligible_rows=0,pit_status='BLOCKED',source_sha256=hashes,notes='Observation matches, including YTD aggregates, are not individual raw-row verification or PIT approval. Net loan mapping and sign convention are local candidates; provider semantics/vintage unverified.')
        o.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.stage4b_',dir=o.parent))
        try:
            for n,rows in [('p2_reconciliation_evidence_stage4b.csv',evidence),('p2_raw_component_links_stage4b.csv',links),('reconciliation_triage_stage4b.csv',newtri),('fundamental_metadata_stage4b_EXPLORATORY.csv',newmeta)]:write(tmp/n,rows)
            if frame is not None:
                for c in ['stage4b_reconciliation_observation_ids','stage4b_participates_in_reconciliation','stage4b_raw_vintage_verified','stage4b_pit_eligible']:req(c not in frame,'Unexpected existing field '+c)
                ids=[';'.join(lookup.get(tuple(r[c] for c in KEY),[])) for r in frame.to_dict('records')];frame['stage4b_reconciliation_observation_ids']=ids;frame['stage4b_participates_in_reconciliation']=[bool(i) for i in ids];frame['stage4b_raw_vintage_verified']=False;frame['stage4b_pit_eligible']=False
                f=tmp/'fundamental_stage4b_EXPLORATORY_ONLY.parquet';frame.to_parquet(f,index=False,engine='pyarrow');back=pd.read_parquet(f,engine='pyarrow');compare(back.to_dict('records'),meta);req(back.pit_eligible.eq(False).all() and back.available_date.isna().all() and back.stage4b_pit_eligible.eq(False).all() and back.stage4b_participates_in_reconciliation.sum()==len(lookup),'Output gate failed')
            req(all(sha(Path(p))==h for p,h in hashes.items()),'Input changed');(tmp/'execution_summary_stage4b.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8');req(not o.exists(),'Output exists');os.rename(tmp,o)
        finally:
            if tmp.exists():shutil.rmtree(tmp)
        print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2,ensure_ascii=False));print('OUTPUT:',o);return report
    return execute


# Final review queues: explicit blockers, not new evidence or approved mappings.
def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    if not rows:
        raise ValueError(f'Unexpected empty queue: {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


P3_ACTIONS = {
    'BASIS_INCOMPATIBLE_SEPARATE_VS_CONSOLIDATED_RAW': ('REPORT_BASIS', 'Obtain explicit provider report basis and compare like-for-like; do not treat separate vs consolidated difference as a raw error.'),
    'RAW_WINDOW_DOES_NOT_COVER_REQUIRED_PERIOD': ('HISTORY', 'Obtain missing historical periods with original publication and vintage evidence; do not impute.'),
    'SEPARATE_FACT_ONLY_CATALOG_GAP': ('BASIS_AND_MAPPING', 'Retain separate-report fact; obtain matching basis and explicit canonical item mapping.'),
    'MISSING_CANONICAL_CATALOG_ITEM': ('MAPPING', 'Find documented provider metric or extract a new source-backed field; do not assign an existing code by name alone.'),
    'SEPARATE_FACT_ONLY_BASIS_AND_HISTORY_GAP': ('BASIS_AND_HISTORY', 'Obtain matching report basis and required historical periods; do not aggregate partial data.'),
}


def build_queues(stage3, a, b, out):
    triage = read_rows(b/'reconciliation_triage_stage4b.csv')
    review = read_rows(stage3/'financial_value_reconciliation_review_stage2_UNCHANGED.csv')
    by_id = {r['observation_id']: r for r in review}
    check(len(by_id)==len(review)==len(triage)==94, 'Invalid reconciliation snapshot')
    check(len({r['observation_id'] for r in triage})==94, 'Duplicate observation ID')
    p3=[]
    for t in triage:
        if t['stage4b_status'] != 'P3_PENDING':
            continue
        v=by_id[t['observation_id']]
        disposition=v['v7_disposition']
        check(disposition in P3_ACTIONS, f'Unexpected P3 disposition: {disposition}')
        blocker, action=P3_ACTIONS[disposition]
        p3.append(dict(t, original_disposition=disposition, blocker=blocker,
                       raw_periods_required=v['raw_periods_required'],
                       raw_periods_found=v['raw_periods_found'],
                       official_printed_page=v['official_printed_page'],
                       next_action=action, status='PENDING_NEW_EVIDENCE',
                       pit_eligible=False))
    check(len(p3)==69, 'Expected 69 unresolved P3 observations')
    reg=read_rows(a/'disclosure_register_stage4.csv')
    check(len(reg)==len({(r['ticker'],r['fiscal_period']) for r in reg})==56, 'Invalid register')
    pending=[]; sessions=[]
    for r in reg:
        key=dict(ticker=r['ticker'], fiscal_period=r['fiscal_period'])
        if not r['publication_date_evidence']:
            pending.append(dict(key, fiscal_period_end=r['fiscal_period_end'],
                           status='PENDING_PRIMARY_DISCLOSURE',
                           next_action='Find original bank/exchange filing with dated release; do not infer date from quarter end.',
                           pit_eligible=False))
        if r['stage4_observed_trade_status']!='CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER':
            sessions.append(dict(key, publication_date_evidence=r['publication_date_evidence'],
                                 candidate_session=r['model_first_session_conservative'],
                                 status='PENDING_INDEPENDENT_TRADE_EVIDENCE', pit_eligible=False))
    check(len(pending)==25 and len(sessions)==52, 'Unexpected disclosure/session counts')
    meta=read_rows(b/'fundamental_metadata_stage4b_EXPLORATORY.csv')
    check(len(meta)==2016 and all(not r['available_date'] and not r['announce_date'] and
          all(r[c].lower()=='false' for c in ('pit_eligible','value_verified','available_date_verified','stage4b_pit_eligible','stage4b_raw_vintage_verified')) for r in meta), 'Final PIT gate failed')
    check(all(r['stage4_pit_eligible'].lower()=='false' and r['stage4b_pit_eligible'].lower()=='false' for r in triage), 'Unsafe final triage')
    write_rows(out/'stage4c_pending_p3.csv',p3)
    write_rows(out/'stage4d_pending_disclosures.csv',pending)
    write_rows(out/'pending_independent_trade_evidence.csv',sessions)
    return dict(p3_pending=len(p3),p3_breakdown=dict(Counter(r['blocker'] for r in p3)),
                undated_bank_quarters=len(pending),undated_by_ticker=dict(sorted(Counter(r['ticker'] for r in pending).items())),
                bank_quarters_without_observed_trade_evidence=len(sessions), full_exchange_calendar_verified=False,
                pit_eligible_rows=0,pit_status='BLOCKED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--stage3-dir',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--csv-only',action='store_true',help='Explicit diagnostic mode; no Parquet validation or output')
    args=p.parse_args()
    root=args.project_root.resolve()
    stage3=(args.stage3_dir or root/'NCKH_DISCLOSURE_VERIFICATION_STAGE3').resolve()
    source=(args.source or root/'data/research/fund_quarterly_unverified.parquet').resolve()
    out=(args.output_dir or root/'outputs/quality'/('stage4_all_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    names=['fundamental_research_metadata_stage3.csv','financial_disclosure_evidence_register_stage3.csv','financial_value_reconciliation_TRIAGE_stage3.csv','financial_value_reconciliation_review_stage2_UNCHANGED.csv']
    inputs=[stage3/n for n in names]+([] if args.csv_only and not source.exists() else [source])
    for path in inputs:
        check(path.is_file(),f'Missing input: {path}')
        check(out!=path and out not in path.parents, f'Unsafe output: {out}')
    check(not out.exists(),f'Output already exists: {out}')
    if not args.csv_only:
        try:
            import pandas, pyarrow
        except ImportError as e:
            raise RuntimeError('Install pandas and pyarrow in the project virtual environment') from e
    hashes={str(path):digest(path) for path in inputs}
    out.mkdir(parents=True,exist_ok=False)
    status=out/'run_status.json'
    status.write_text(json.dumps({'status':'IN_PROGRESS'},indent=2),encoding='utf8')
    try:
        print('=== Stage 4A: P1 ===',flush=True)
        a=_stage4a()(stage3,source if source.exists() else None,out/'stage4a',args.csv_only)
        print('=== Stage 4B: P2 ===',flush=True)
        b=_stage4b()(out/'stage4a',stage3,source if source.exists() else None,out/'stage4b',args.csv_only)
        print('=== Stage 4C/D: pending evidence queues ===',flush=True)
        q=build_queues(stage3,out/'stage4a',out/'stage4b',out)
        check(all(digest(Path(path))==h for path,h in hashes.items()),'Input changed during run')
        result=dict(stage='4_ALL',run_status='PASS_CSV_ONLY' if args.csv_only else 'PASS_TECHNICAL',raw_rows=b['raw_rows'],
                    p1_numeric_matches=a['source_numeric_matches'],p2_reconciled=b['p2_observations_reconciled'],
                    reconciled_observations=b['observations_reconciled_total'],total_observations=94,
                    dated_bank_quarters=b['dated_bank_quarters'],total_bank_quarters=56,
                    observed_trade_bank_quarters=b['independently_observed_trade_bank_quarters'],
                    raw_values_modified=b['raw_values_modified'],parquet_integration=b['parquet_integration'],
                    raw_vintage_verified_rows=0,**q,source_sha256=hashes,
                    notes='Stage 4A/B replay reviewed evidence snapshots. Stage 4C/D generate pending review queues only. No new external verification, no PIT approval.')
        (out/'execution_summary_stage4_all.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
        status.write_text(json.dumps({'status':result['run_status']},indent=2),encoding='utf8')
        print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2,ensure_ascii=False))
        print('OUTPUT:',out)
        return result
    except BaseException as exc:
        status.write_text(json.dumps({'status':'FAILED','error':str(exc)},indent=2),encoding='utf8')
        raise


if __name__=='__main__':
    main()
