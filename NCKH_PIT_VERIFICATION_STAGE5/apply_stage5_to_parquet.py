"""Safely enrich an UNMODIFIED original Fundamental Parquet with Stage5 audit fields.

Always outputs exploratory-only data in a numbered run. Never creates an approved
PIT feature store. Requires pandas + pyarrow in the project .venv.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from decimal import Decimal, InvalidOperation
from pit_policy import KEYS, read_csv, sha256

STAGE=Path(__file__).resolve().parent
AUDIT=STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv'
ANNOTATION=[
 'stage5_evidence_level', 'stage5_document_figure_checked',
 'stage5_independent_exchange_session_verified', 'stage5_exchange_evidence_tier',
 'stage5_market_evidence_url', 'stage5_ticker_evidence_url',
 'stage5_verified_exchange_session', 'stage5_document_origin_candidate_session',
 'stage5_document_origin_candidate_at_eod_vn',
 'stage5_candidate_time_is_policy_not_source_timestamp',
 'stage5_raw_feed_historical_snapshot_verified', 'stage5_raw_feed_report_basis_verified',
 'stage5_report_origin_historical_version_verified', 'stage5_value_verified_for_pit',
 'stage5_available_date_verified', 'stage5_pit_eligible',
 'stage5_pit_block_reasons', 'stage5_status'
]


def next_run(output_root):
    root=Path(output_root)
    root.mkdir(parents=True,exist_ok=True)
    for n in range(1,100000):
        p=root/f'run_{n:03d}'
        try:
            p.mkdir(exist_ok=False)
            return p
        except FileExistsError:
            pass
    raise RuntimeError('Too many run folders')


def apply(source, audit_csv, output_root):
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError('Install pandas and pyarrow in the project .venv') from exc
    src=Path(source).resolve(); audit=Path(audit_csv).resolve(); root=Path(output_root).resolve()
    if not src.is_file() or not audit.is_file():
        raise FileNotFoundError('Missing original Parquet or Stage5 audit CSV')
    # Verify that the prepared CSV still matches the tested Stage5 build. If
    # anything was changed after build, stop and require a clean rebuild first.
    generated_hashes = STAGE/'outputs'/'OUTPUT_SHA256.json'
    audit_summary = STAGE/'outputs'/'execution_summary_stage5.json'
    if not generated_hashes.exists() or not audit_summary.exists():
        raise FileNotFoundError('Stage5 evidence manifests missing. Run build_stage5.py first')
    hashes = json.loads(generated_hashes.read_text(encoding='utf-8'))
    if sha256(audit) != hashes.get('fundamental_stage5_EXPLORATORY_ONLY.csv'):
        raise ValueError('Stage5 audit CSV hash differs from tested build: rebuild before Parquet export')
    original_source_hashes = json.loads(audit_summary.read_text(encoding='utf-8'))['inputs_sha256']
    source_checks = {
        'metadata_stage4':STAGE/'stage4_snapshot'/'fundamental_research_stage4_EXPLORATORY_ONLY.csv',
        'disclosure_stage3':STAGE/'stage4_snapshot'/'financial_disclosure_evidence_register_stage3.csv',
        'figure_stage4':STAGE/'stage4_snapshot'/'document_figure_to_raw_audit_stage4.csv',
        'reconciliation_stage4':STAGE/'stage4_snapshot'/'financial_value_reconciliation_stage4.csv',
        'new_and_inherited_sessions':STAGE/'evidence'/'verified_exchange_session_evidence_stage5.csv',
    }
    for label, f in source_checks.items():
        if sha256(f) != original_source_hashes[label]:
            raise ValueError(f'Stage5 source evidence changed after audit build ({label}): rebuild and retest')
    if src.suffix.lower()!='.parquet':
        raise ValueError('Use the original unverified .parquet file, not CSV')
    if root in (src.parent,audit.parent,STAGE,src) or src in root.parents or root == Path('/'):
        raise ValueError('Choose separate output directory, not input location')
    snapshot=read_csv(audit)
    if len(snapshot)!=2016:
        raise ValueError('Expected exactly 2016 audited rows')
    for col in [*KEYS,'value','available_date','pit_eligible',*ANNOTATION]:
        if col not in snapshot[0]:
            raise ValueError('Stage5 audit missing '+col)
    if any(r['pit_eligible']!='False' or r['stage5_pit_eligible']!='False' or r['available_date'] or
           r['stage5_raw_feed_historical_snapshot_verified']!='False' for r in snapshot):
        raise ValueError('Stage5 audit contains unauthorized PIT approval')
    if sum(r['stage5_document_figure_checked']=='True' for r in snapshot)!=13:
        raise ValueError('13 Stage4 figure matches missing')
    if sum(r['stage5_independent_exchange_session_verified']=='True' for r in snapshot)!=144:
        raise ValueError('4 bank-quarter sessions must be independently verified')
    keys=[tuple(r[k] for k in KEYS) for r in snapshot]
    if len(set(keys))!=2016:
        raise ValueError('Duplicate Stage5 audit row keys')
    try:
        raw=pd.read_parquet(src)
    except (ImportError,ValueError) as exc:
        raise RuntimeError('Read Parquet failed: install pyarrow into the project .venv') from exc
    if len(raw)!=2016 or not set([*KEYS,'value']).issubset(raw.columns):
        raise ValueError('Input Parquet row count or schema differs')
    if raw.duplicated(list(KEYS)).any():
        raise ValueError('Duplicate keys found in original Parquet')
    if any(c in raw.columns for c in ANNOTATION):
        raise ValueError('Provide original Parquet, not one already annotated Stage5')
    orig=raw.copy()
    orig['_original_order']=range(len(raw))
    parsed=pd.DataFrame(snapshot)[list(KEYS)+['value']+ANNOTATION].rename(columns={'value':'_audit_value'})
    df=orig.merge(parsed,on=list(KEYS),how='left',validate='one_to_one',indicator=True)
    if len(df)!=2016 or not df['_merge'].eq('both').all():
        raise ValueError('Stage5 audit does not match original raw Parquet keys')
    for original, audited in zip(df['value'],df['_audit_value']):
        try:
            if Decimal(str(original))!=Decimal(str(audited)):
                raise ValueError('Original Parquet value changed vs Stage5 audit')
        except InvalidOperation as exc:
            raise ValueError('Invalid numeric value in original Parquet') from exc
    df=df.sort_values('_original_order').drop(columns=['_original_order','_audit_value','_merge'])
    for date_col in ('announce_date','available_date'):
        if date_col in df:
            df['stage5_original_'+date_col+'_PRESERVED_NOT_PIT']=df[date_col]
        df[date_col]=pd.NaT
    for flag in ('pit_eligible','value_verified','available_date_verified',
                 'raw_feed_provenance_verified','raw_metric_verified'):
        df[flag]=False
    df['availability_status']='UNVERIFIED'
    df['metadata_stage']='STAGE5_PIT_LINEAGE_AND_EXCHANGE_SESSIONS_EXPLORATORY_ONLY'
    # Create a numbered output ONLY after all validation has passed.
    out=next_run(root)
    dest=out/'fundamental_stage5_EXPLORATORY_ONLY.parquet'
    try:
        df.to_parquet(dest,index=False)
    except Exception as exc:
        raise RuntimeError('Failed writing Parquet; ensure pyarrow is installed. Empty failed run folder kept for investigation') from exc
    manifest={
        'stage':'STAGE5_PARQUET_APPLY', 'raw_rows':len(df),
        'rows_with_verified_independent_session':144,
        'matched_PDF_figures':13,
        'pit_eligible_rows':0,'pit_status':'BLOCKED',
        'input_parquet_path':str(src), 'input_parquet_sha256':sha256(src),
        'input_audit_path':str(audit), 'input_audit_sha256':sha256(audit),
        'output_parquet_path':str(dest),'output_parquet_sha256':sha256(dest),
        'note':'Exploratory-only copy. All available_date, value_verified and pit_eligible unset. No silent PIT promotion.'
    }
    (out/'execution_summary_stage5_apply.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(manifest,indent=2,ensure_ascii=False))
    return manifest


if __name__=='__main__':
    a=argparse.ArgumentParser(description='Create a non-overwriting Stage5 audit Parquet, ALWAYS exploratory-only')
    a.add_argument('--source',required=True)
    a.add_argument('--audit-csv',default=str(AUDIT))
    a.add_argument('--output-root',required=True)
    z=a.parse_args()
    apply(z.source,z.audit_csv,z.output_root)
