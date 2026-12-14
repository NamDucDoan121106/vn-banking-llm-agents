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
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage4a-dir',required=True);p.add_argument('--stage3-dir',required=True);p.add_argument('--source');p.add_argument('--output-dir');p.add_argument('--csv-only',action='store_true');a=p.parse_args();execute(a.stage4a_dir,a.stage3_dir,a.source,a.output_dir or Path('outputs/quality')/('disclosure_stage4b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')),a.csv_only)
