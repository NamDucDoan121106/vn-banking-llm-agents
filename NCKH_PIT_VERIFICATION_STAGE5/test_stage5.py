"""Run with: python -m unittest discover -s . -p test_stage5.py -v"""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_stage5
import pit_policy
import apply_stage5_to_parquet

STAGE=Path(__file__).resolve().parent
META=STAGE/'stage4_snapshot'/'fundamental_research_stage4_EXPLORATORY_ONLY.csv'
REG=STAGE/'stage4_snapshot'/'financial_disclosure_evidence_register_stage3.csv'
FIG=STAGE/'stage4_snapshot'/'document_figure_to_raw_audit_stage4.csv'
SES=STAGE/'evidence'/'verified_exchange_session_evidence_stage5.csv'

class Stage5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta=pit_policy.read_csv(META)
        cls.register=pit_policy.read_csv(REG)
        cls.figures=pit_policy.read_csv(FIG)
        cls.sessions=pit_policy.read_csv(SES)

    def validate(self, meta=None, reg=None, fig=None, ses=None):
        return pit_policy.validation_inputs(meta if meta is not None else self.meta,
          reg if reg is not None else self.register,
          fig if fig is not None else self.figures,
          ses if ses is not None else self.sessions)

    def test_01_exact_bank_quarters(self):
        _,reg,_,_=self.validate()
        self.assertEqual(len(reg),56)
        self.assertEqual(len({k[0] for k in reg}),7)
        self.assertEqual(sum(bool(x['publication_date_evidence']) for x in self.register),31)

    def test_02_pit_never_preapproved(self):
        self.assertTrue(all(x['pit_eligible']=='False' and not x['available_date'] for x in self.meta))
        self.assertEqual(len(self.meta),2016)

    def test_03_hose_sessions_exact(self):
        _,_,_,session=self.validate()
        self.assertEqual(session[('TCB','2025-Q3')]['verified_session_date'],'2025-10-22')
        self.assertEqual(session[('BID','2025-Q3')]['verified_session_date'],'2025-10-31')
        self.assertEqual(sum(x['source_tier']=='HOSE_OFFICIAL_DOCUMENT' for x in self.sessions),2)

    def test_04_inherited_secondary_not_official_hose(self):
        _,_,_,session=self.validate()
        for bank in ('BID','MBB'):
            s=session[(bank,'2026-Q3')]
            self.assertEqual(s['official_hose_document_verified'],'False')
            self.assertEqual(s['verified_session_date'],'2026-11-02')

    def test_05_pdf_raw_match_and_basis(self):
        _,_,f,_=self.validate()
        self.assertEqual(len(f),13)
        self.assertEqual(set(x[0] for x in f),{'BID','TCB'})

    def test_06_wrong_fig_value_fails(self):
        f=copy.deepcopy(self.figures);f[0]['pdf_value_vnd_million']='1'
        with self.assertRaises(ValueError):self.validate(fig=f)

    def test_07_wrong_unit_fails(self):
        m=copy.deepcopy(self.meta)
        idx=next(i for i,x in enumerate(m) if x['stage4_document_figure_reference_checked']=='True')
        m[idx]['unit']='USD'
        with self.assertRaises(ValueError):self.validate(meta=m)

    def test_08_forged_old_PIT_fails(self):
        m=copy.deepcopy(self.meta);m[0]['pit_eligible']='True'
        with self.assertRaises(ValueError):self.validate(meta=m)

    def test_09_forged_old_available_date_fails(self):
        m=copy.deepcopy(self.meta);m[0]['available_date']='2024-12-31'
        with self.assertRaises(ValueError):self.validate(meta=m)

    def test_10_duplicated_raw_key_fails(self):
        m=copy.deepcopy(self.meta);m[1]=dict(m[0])
        with self.assertRaises(ValueError):self.validate(meta=m)

    def test_11_missing_raw_row_fails(self):
        with self.assertRaises(ValueError):self.validate(meta=self.meta[:-1])

    def test_12_same_day_is_too_early(self):
        s=copy.deepcopy(self.sessions);s[0]['verified_session_date']='2025-10-21'
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_13_fake_HOSE_host_fails(self):
        s=copy.deepcopy(self.sessions);s[0]['market_session_evidence_url']='https://fake.hsx.vn/does-not-count.pdf'
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_14_secondary_cannot_claim_OFFICIAL(self):
        s=copy.deepcopy(self.sessions)
        idx=next(i for i,x in enumerate(s) if x['source_tier']=='INDEPENDENT_SECONDARY_PRICE_HISTORY')
        s[idx]['official_hose_document_verified']='True'
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_15_missing_trade_evidence_fails(self):
        s=copy.deepcopy(self.sessions);s[0]['ticker_trade_evidence_url']=''
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_16_date_evidence_must_match_registry(self):
        s=copy.deepcopy(self.sessions);s[0]['publication_date']='2025-10-20'
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_17_bad_date_format_rejected(self):
        s=copy.deepcopy(self.sessions);s[0]['verified_session_date']='22/10/2025'
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_18_false_session_flag_rejected(self):
        s=copy.deepcopy(self.sessions);s[0]['independent_session_verified']='False'
        with self.assertRaises(ValueError):self.validate(ses=s)

    def test_19_policy_annotation_no_pit(self):
        meta,reg,fig,ses=self.validate()
        m=meta[('TCB','2025-Q3','balance','BS_TOTAL_ASSETS')]
        row=pit_policy.annotate_one(m,reg[('TCB','2025-Q3')],fig[('TCB','2025-Q3','balance','BS_TOTAL_ASSETS')],ses[('TCB','2025-Q3')])
        self.assertEqual(row['stage5_document_origin_candidate_session'],'2025-10-22')
        self.assertEqual(row['stage5_document_origin_candidate_at_eod_vn'],'2025-10-22T16:00:00+07:00')
        self.assertEqual(row['stage5_pit_eligible'],'False')
        self.assertEqual(row['available_date'],'')
        self.assertIn('RAW_FEED_HISTORICAL_SNAPSHOT_MISSING',row['stage5_pit_block_reasons'])

    def test_20_build_outputs_exact(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            s=build_stage5.build(out)
            self.assertEqual((s['raw_rows'],s['rows_with_official_publication_metadata'],s['rows_with_independently_verified_session_metadata'],s['pit_eligible_rows']),(2016,1116,144,0))
            self.assertEqual(s['status_breakdown'],{'EXPLORATORY_ONLY':1103,'MISSING_RELEASE_DATE':900,'REVIEW_PILOT_13_NOT_BACKTEST':13})
            self.assertEqual(len(pit_policy.read_csv(out/'fundamental_stage5_EXPLORATORY_ONLY.csv')),2016)
            self.assertEqual(len(pit_policy.read_csv(out/'bank_quarter_pit_evidence_register_stage5.csv')),56)
            self.assertEqual(len(pit_policy.read_csv(out/'financial_value_reconciliation_stage4_PRESERVED.csv')),94)

    def test_21_rebuild_deterministic_sha256(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            build_stage5.build(out)
            digest=pit_policy.sha256(out/'fundamental_stage5_EXPLORATORY_ONLY.csv')
            build_stage5.build(out)
            self.assertEqual(digest,pit_policy.sha256(out/'fundamental_stage5_EXPLORATORY_ONLY.csv'))

    def test_22_review_queue_and_checklist(self):
        out=STAGE/'outputs'
        if not (out/'source_lineage_manual_checklist_13_stage5.csv').exists():build_stage5.build()
        q=pit_policy.read_csv(out/'source_lineage_manual_checklist_13_stage5.csv')
        self.assertEqual(len(q),13)
        self.assertTrue(all(not x['vnstock_api_historical_snapshot_sha256'] for x in q))
        pilot=pit_policy.read_csv(out/'pilot_13_report_origin_CANDIDATES_NOT_PIT.csv')
        self.assertTrue(all(x['report_origin_pit_eligible']=='False' for x in pilot))

    def test_23_backtest_is_blocked(self):
        data=pit_policy.read_csv(STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv')
        with self.assertRaisesRegex(RuntimeError,'BLOCKED'):
            pit_policy.check_no_backtest(data)

    def test_24_tampering_flags_does_not_bypass_guard(self):
        x={'pit_eligible':'True','stage5_pit_eligible':'True','available_date':'2025-10-22'}
        with self.assertRaisesRegex(RuntimeError,'BLOCKED'):
            pit_policy.check_no_backtest([x])

    def test_25_numbered_outputs_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            a=apply_stage5_to_parquet.next_run(d);(a/'hi.txt').write_text('keep')
            b=apply_stage5_to_parquet.next_run(d)
            self.assertEqual((a.name,b.name),('run_001','run_002'))
            self.assertEqual((a/'hi.txt').read_text(),'keep')

    def test_26_parquet_apply_simulated_correct_no_overwrite(self):
        try:import pandas as pd
        except ImportError:self.skipTest('pandas unavailable')
        rows=self.meta
        # CSV values are saved as plain strings, exactly as read by pyarrow for values.
        src_raw=pd.DataFrame([{k:r[k] for k in [*pit_policy.KEYS,'value','unit']} for r in rows])
        src_raw['available_date']='';src_raw['announce_date']=''
        with tempfile.TemporaryDirectory() as d:
            inp=Path(d)/'fund_quarterly_unverified.parquet';inp.write_bytes(b'unchanged-source')
            out=Path(d)/'exported'
            def fake_to_parquet(frame,path,index=False):
                self.assertEqual(len(frame),2016)
                self.assertEqual(frame['pit_eligible'].sum(),0)
                self.assertEqual(frame['value_verified'].sum(),0)
                self.assertEqual(frame['stage5_independent_exchange_session_verified'].eq('True').sum(),144)
                Path(path).write_bytes(b'fake-test-parquet-output')
            with patch.object(pd,'read_parquet',return_value=src_raw),patch.object(pd.DataFrame,'to_parquet',new=fake_to_parquet):
                first=apply_stage5_to_parquet.apply(inp, STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv',out)
                second=apply_stage5_to_parquet.apply(inp, STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv',out)
            self.assertEqual(first['pit_status'],'BLOCKED')
            self.assertTrue((out/'run_001'/'execution_summary_stage5_apply.json').exists())
            self.assertTrue((out/'run_002'/'execution_summary_stage5_apply.json').exists())
            self.assertEqual(inp.read_bytes(),b'unchanged-source')

    def test_27_parquet_value_tamper_rejected_before_export(self):
        try:import pandas as pd
        except ImportError:self.skipTest('pandas unavailable')
        raw=pd.DataFrame([{k:r[k] for k in [*pit_policy.KEYS,'value']} for r in self.meta])
        raw.loc[0,'value']='999'
        with tempfile.TemporaryDirectory() as d:
            inp=Path(d)/'raw.parquet';inp.write_bytes(b'raw')
            out=Path(d)/'out'
            with patch.object(pd,'read_parquet',return_value=raw):
                with self.assertRaisesRegex(ValueError,'value changed'):
                    apply_stage5_to_parquet.apply(inp,STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv',out)
            self.assertFalse(out.exists())

    def test_28_13_figures_do_not_approve_pit(self):
        data=pit_policy.read_csv(STAGE/'outputs'/'pilot_13_report_origin_CANDIDATES_NOT_PIT.csv')
        self.assertEqual(sum(x['document_figure_matches_raw_numeric']=='True' and bool(x['first_independently_verified_session']) for x in data),13)
        self.assertEqual(sum(x['raw_feed_pit_eligible']=='True' for x in data),0)

    def test_29_modified_stage5_audit_file_rejected_by_digest(self):
        original=(STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv').read_bytes()
        with tempfile.TemporaryDirectory() as d:
            changed=Path(d)/'changed_audit.csv'
            changed.write_bytes(original + b'\n')
            inp=Path(d)/'raw.parquet'; inp.write_bytes(b'placeholder-original')
            with self.assertRaisesRegex(ValueError,'hash differs'):
                apply_stage5_to_parquet.apply(inp,changed,Path(d)/'out')
            self.assertFalse((Path(d)/'out').exists())

    def test_30_all_generated_stage5_dates_remain_unapproved(self):
        data=pit_policy.read_csv(STAGE/'outputs'/'fundamental_stage5_EXPLORATORY_ONLY.csv')
        self.assertEqual(len(data),2016)
        self.assertTrue(all(not x['available_date'] for x in data))
        self.assertTrue(all(x['pit_eligible']=='False' and x['value_verified']=='False' and x['stage5_pit_eligible']=='False' for x in data))
        self.assertEqual(sum(x['stage5_status']=='REVIEW_PILOT_13_NOT_BACKTEST' for x in data),13)

if __name__=='__main__':unittest.main(verbosity=2)
