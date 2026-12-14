"""Stage5 reproducible audit builder: 2,016 raw rows, 56 bank-quarters, 4 verified sessions.

No HTTP requests, no API refresh, no pseudo verification. No new PIT-eligible rows.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from datetime import date
import hashlib
import json
from pit_policy import (
    PROJECT_STAGE, KEYS, read_csv, write_csv, sha256, validation_inputs,
    normalized_quarter, annotate_one, as_bool,
)

STAGE = Path(__file__).resolve().parent
SOURCE_DIR = STAGE / 'stage4_snapshot'
EVIDENCE_DIR = STAGE / 'evidence'
DEFAULT_OUT = STAGE / 'outputs'


def build(output_dir=DEFAULT_OUT, source_dir=SOURCE_DIR, evidence_dir=EVIDENCE_DIR):
    out = Path(output_dir).resolve()
    source_dir = Path(source_dir).resolve()
    evidence_dir = Path(evidence_dir).resolve()
    if out in (source_dir, evidence_dir) or out == STAGE or out == source_dir.parent:
        raise ValueError('Output may not overwrite inputs or project Stage folder')
    files = {
        'metadata_stage4': source_dir/'fundamental_research_stage4_EXPLORATORY_ONLY.csv',
        'disclosure_stage3': source_dir/'financial_disclosure_evidence_register_stage3.csv',
        'figure_stage4': source_dir/'document_figure_to_raw_audit_stage4.csv',
        'reconciliation_stage4': source_dir/'financial_value_reconciliation_stage4.csv',
        'new_and_inherited_sessions': evidence_dir/'verified_exchange_session_evidence_stage5.csv',
    }
    for p in files.values():
        if not p.is_file(): raise FileNotFoundError(p)
    meta, registry, figures, reconciliation, sessions = [read_csv(p) for p in files.values()]
    if len(reconciliation) != 94:
        raise ValueError('Stage4 94 observations changed unexpectedly')
    meta_ix, reg_ix, fig_ix, session_ix = validation_inputs(meta, registry, figures, sessions)
    # Annotate input in original order; no merges that multiply rows or reorder source.
    result = []
    for row in meta:
        quarter_key = (row['ticker'], row['fiscal_period'])
        key = tuple(row[k] for k in KEYS)
        result.append(annotate_one(row, reg_ix[quarter_key], fig_ix.get(key), session_ix.get(quarter_key)))

    # Bank-quarter inventory: 56 entries, includes Stage3 independent evidence unchanged.
    quarter_inventory = []
    for r in registry:
        q = (r['ticker'], r['fiscal_period'])
        s = session_ix.get(q)
        quarter_inventory.append({
            'ticker': q[0], 'fiscal_period': q[1],
            'official_publication_date': r['publication_date_evidence'],
            'date_evidence_level': r['date_evidence_level'],
            'stage3_observed_candidate_UNVERIFIED': r['model_first_session_conservative'],
            'stage5_independent_session_verified': 'True' if s else 'False',
            'stage5_exchange_session': s['verified_session_date'] if s else '',
            'stage5_exchange_evidence_tier': s['source_tier'] if s else '',
            'stage5_exchange_source_url': s['market_session_evidence_url'] if s else '',
            'stage5_stock_trade_source_url': s['ticker_trade_evidence_url'] if s else '',
            'stage5_session_provenance': s['recorded_in_stage'] if s else '',
            'stage5_official_hose_document': s['official_hose_document_verified'] if s else 'False',
            'pit_eligible': 'False',
            'review_next': ('RAW_FEED_AND_DOCUMENT_VERSION_PROVENANCE_REQUIRED' if s else 'INDEPENDENT_EXCHANGE_SESSION_MISSING'),
        })

    candidates = []
    for f in figures:
        q = (f['ticker'], normalized_quarter(f['fiscal_period']))
        s = session_ix.get(q)
        r = reg_ix[q]
        if not s: raise ValueError('13 pilot figures must have verified session evidence')
        candidates.append({
            'observation_id': f['observation_id'], 'ticker': q[0], 'fiscal_period': q[1],
            'statement_type': f['statement_type'], 'item_code': f['item_code'], 'metric_code': f['metric_code'],
            'report_basis_in_document': 'CONSOLIDATED',
            'period_scope_in_document': 'AS_OF_2025-09-30' if f['statement_type']=='balance' else 'QTD_2025Q3',
            'value_vnd_million': f['pdf_value_vnd_million'],
            'raw_value_vnd_million': f['raw_value_vnd_million'],
            'financial_document_url': f['source_url'],
            'pdf_printed_page': f['pdf_printed_page'],
            'document_figure_matches_raw_numeric': 'True',
            'official_release_date': r['publication_date_evidence'],
            'first_independently_verified_session': s['verified_session_date'],
            'session_source_tier': s['source_tier'],
            'session_market_evidence_url': s['market_session_evidence_url'],
            'session_ticker_evidence_url': s['ticker_trade_evidence_url'],
            'conservative_end_of_session_check_timestamp_POLICY': s['verified_session_date'] + 'T16:00:00+07:00',
            'time_note': 'Derived conservative modelling cutoff after market close, NOT observed filing time or feed availability',
            'raw_vnstock_report_basis_verified': 'False',
            'raw_vnstock_historical_snapshot_verified': 'False',
            'report_original_first_version_archive_verified': 'False',
            'source_file_sha256_for_archival_version': '',
            'archival_version_identity_evidence_url': '',
            'independent_reviewer': '',
            'independent_review_date': '',
            'human_approval_state': 'PENDING',
            'raw_feed_pit_eligible': 'False',
            'report_origin_pit_eligible': 'False',
            'release_status': 'BLOCKED_MISSING_RAW_LINEAGE_AND_DOCUMENT_VERSION'
        })

    # This is explicitly a manual evidence checklist, not an approval control.
    checklist = []
    for c in candidates:
        checklist.append({
            'observation_id': c['observation_id'], 'ticker': c['ticker'], 'fiscal_period': c['fiscal_period'],
            'source_document_url': c['financial_document_url'],
            'document_current_sha256_manual': '',
            'document_first_published_copy_archival_source': '',
            'document_first_version_sha256': '',
            'document_first_version_provenance_proof': '',
            'vnstock_original_api_endpoint_and_source': '',
            'vnstock_report_basis_explicit_original_metadata': '',
            'vnstock_api_first_historical_snapshot_timestamp_with_timezone': '',
            'vnstock_api_historical_snapshot_sha256': '',
            'vnstock_api_revision_or_changelog_evidence': '',
            'metric_scope_check_snapshot_or_qtd': c['period_scope_in_document'],
            'reviewer_name': '', 'reviewed_on_yyyy_mm_dd': '',
            'manual_action_required': 'Collect independent original artifacts and hashes; do not edit PIT flags in Stage5',
        })

    # Full 2016-row review queue sorted by priority, with source for each blocker.
    priority_order = {'REVIEW_PILOT_13_NOT_BACKTEST': 1, 'EXPLORATORY_ONLY': 2, 'MISSING_RELEASE_DATE': 3}
    review_queue = [{
        'priority': str(priority_order[x['stage5_status']]),
        'ticker': x['ticker'], 'fiscal_period': x['fiscal_period'],
        'statement_type': x['statement_type'], 'item_code': x['item_code'],
        'has_official_publication_date': str(bool(x.get('publication_date_evidence'))),
        'document_figure_checked': x['stage5_document_figure_checked'],
        'verified_independent_session': x['stage5_independent_exchange_session_verified'],
        'verified_session': x['stage5_verified_exchange_session'],
        'blocking_reasons': x['stage5_pit_block_reasons'],
        'next_action': ('REVIEW_13_CANDIDATE_PROVENANCE' if x['stage5_status']=='REVIEW_PILOT_13_NOT_BACKTEST' else
                        ('CHECK_OFFICIAL_RELEASE_DATE' if x['stage5_status']=='MISSING_RELEASE_DATE' else 'COLLECT_ORIGINAL_DOCUMENT_FIGURES_AND_REVISION_PROOF')),
    } for x in result]
    review_queue.sort(key=lambda x:(int(x['priority']),x['ticker'],x['fiscal_period'],x['statement_type'],x['item_code']))
    by_bank=defaultdict(list)
    for x in result: by_bank[x['ticker']].append(x)
    cov=[]
    for ticker, rows in sorted(by_bank.items()):
        q=[x for x in quarter_inventory if x['ticker']==ticker]
        cov.append({
            'ticker': ticker, 'quarters': len(q), 'raw_rows': len(rows),
            'quarters_with_publication_date': sum(bool(x['official_publication_date']) for x in q),
            'quarters_with_independent_session': sum(x['stage5_independent_session_verified']=='True' for x in q),
            'quarters_with_HOSE_OFFICIAL_SESSION': sum(x['stage5_official_hose_document']=='True' for x in q),
            'rows_with_independent_session_metadata': sum(x['stage5_independent_exchange_session_verified']=='True' for x in rows),
            'rows_with_PDF_figure_verified_and_session': sum(x['stage5_status']=='REVIEW_PILOT_13_NOT_BACKTEST' for x in rows),
            'raw_feed_pit_eligible_rows': 0,
        })
    counters=Counter()
    for x in result:
        counters[x['stage5_status']] += 1
    summary = {
        'stage': PROJECT_STAGE,
        'as_of_review_date': '2026-11-25',
        'bank_quarters': len(quarter_inventory),
        'bank_quarters_with_publication_date': sum(bool(x['official_publication_date']) for x in quarter_inventory),
        'bank_quarters_with_independently_verified_session': len(session_ix),
        'bank_quarters_with_independently_verified_OFFICIAL_HOSE_session': sum(x['source_tier']=='HOSE_OFFICIAL_DOCUMENT' for x in sessions),
        'bank_quarters_with_independent_secondary_session_inherited': sum(x['source_tier']=='INDEPENDENT_SECONDARY_PRICE_HISTORY' for x in sessions),
        'new_bank_quarters_with_official_HOSE_session': 2,
        'raw_rows': len(result),
        'rows_with_official_publication_metadata': sum(bool(x.get('publication_date_evidence')) for x in result),
        'rows_with_independently_verified_session_metadata': sum(x['stage5_independent_exchange_session_verified']=='True' for x in result),
        'document_figures_matched': len(candidates),
        'document_figures_with_official_HOSE_verified_session': sum(c['session_source_tier']=='HOSE_OFFICIAL_DOCUMENT' for c in candidates),
        'reconciliation_observations_retained': len(reconciliation),
        'raw_feed_historical_snapshots_verified': 0,
        'document_first_version_at_release_verified': 0,
        'pit_eligible_rows': 0,
        'pit_status': 'BLOCKED',
        'status_breakdown': dict(sorted(counters.items())),
        'caution': 'Session + current PDF numeric match DOES NOT prove retrospective VNStock feed history or unchanged original document at publication. No Stage5 Fundamental rows approved for PIT training/backtest.',
        'model_decision_rule': 'At or after 16:00 Asia/Ho_Chi_Minh at VERIFIED session, for exploratory document-origin candidates only; not a real filing timestamp. Next execution session must be verified separately.',
        'inputs_sha256': {name: sha256(path) for name, path in files.items()},
    }
    if (summary['bank_quarters_with_publication_date'],summary['rows_with_official_publication_metadata'],summary['rows_with_independently_verified_session_metadata'],summary['document_figures_with_official_HOSE_verified_session']) != (31,1116,144,13):
        raise ValueError(f'Unexpected coverage/count: {summary}')
    if (counters['REVIEW_PILOT_13_NOT_BACKTEST'],counters['MISSING_RELEASE_DATE'],counters['EXPLORATORY_ONLY']) != (13,900,1103):
        raise ValueError('Stage5 status coverage invalid')
    # Only after all input checks and coverage invariants do we write anything.
    out.mkdir(parents=True,exist_ok=True)
    written={
        'fundamental_stage5_EXPLORATORY_ONLY.csv': result,
        'bank_quarter_pit_evidence_register_stage5.csv': quarter_inventory,
        'pilot_13_report_origin_CANDIDATES_NOT_PIT.csv': candidates,
        'source_lineage_manual_checklist_13_stage5.csv': checklist,
        'fundamental_review_queue_2016_stage5.csv': review_queue,
        'coverage_by_bank_stage5.csv': cov,
    }
    for name, data in written.items(): write_csv(out/name,data)
    # Preserve all 94 source reconciliations as an audit reference, not new verification.
    write_csv(out/'financial_value_reconciliation_stage4_PRESERVED.csv',reconciliation)
    (out/'execution_summary_stage5.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    digest={name: sha256(out/name) for name in [*written,'financial_value_reconciliation_stage4_PRESERVED.csv','execution_summary_stage5.json']}
    (out/'OUTPUT_SHA256.json').write_text(json.dumps(digest,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description='NCKH Stage5 — verify independent exchange sessions, preserve PIT block, produce audit evidence')
    p.add_argument('--output-dir',default=str(DEFAULT_OUT))
    p.add_argument('--source-dir',default=str(SOURCE_DIR))
    p.add_argument('--evidence-dir',default=str(EVIDENCE_DIR))
    a=p.parse_args()
    build(a.output_dir,a.source_dir,a.evidence_dir)
