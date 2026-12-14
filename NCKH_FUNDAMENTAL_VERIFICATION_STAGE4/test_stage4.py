"""Run from project root: python -m unittest discover -s NCKH_FUNDAMENTAL_VERIFICATION_STAGE4 -p test_stage4.py -v"""
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from shutil import copytree
from build_stage4 import ROOT, execute, dec, read_csv

class Stage4SafetyTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.out=ROOT/'outputs'; cls.audit=read_csv(cls.out/'document_figure_to_raw_audit_stage4.csv')
  cls.summary=json.loads((cls.out/'execution_summary_stage4.json').read_text(encoding='utf8'))

 def test_01_source_figures_13(self):
  self.assertEqual(len(self.audit),13)
  self.assertEqual(Counter(x['ticker'] for x in self.audit),{'TCB':7,'BID':6})

 def test_02_figure_values_and_raw_conversion_are_exact(self):
  for x in self.audit:
   self.assertEqual(dec(x['pdf_value_vnd_million']),dec(x['raw_value_vnd_million']))
   self.assertEqual(dec(x['absolute_numeric_difference_vnd_million']),0)

 def test_03_pdf_source_vs_raw_source_not_conflated(self):
  for x in self.audit:
   self.assertEqual(x['pdf_figure_checked'],'True')
   self.assertEqual(x['raw_feed_provenance_verified'],'False')
   self.assertEqual(x['report_basis_is_verified_for_raw_feed'],'False')
   self.assertEqual(x['value_verified_for_pit'],'False')

 def test_04_exact_2016_rows_and_1116_dates(self):
  m=read_csv(self.out/'fundamental_research_stage4_EXPLORATORY_ONLY.csv')
  self.assertEqual(len(m),2016)
  self.assertEqual(sum(bool(x['publication_date_evidence']) for x in m),1116)
  self.assertEqual(sum(x['stage4_document_figure_reference_checked']=='True' for x in m),13)

 def test_05_no_pit_flag_leakage(self):
  m=read_csv(self.out/'fundamental_research_stage4_EXPLORATORY_ONLY.csv')
  self.assertTrue(all(x['pit_eligible']=='False' and x['value_verified']=='False' and x['available_date']=='' for x in m))

 def test_06_review_94_preserved_and_81_unresolved(self):
  r=read_csv(self.out/'financial_value_reconciliation_stage4.csv')
  self.assertEqual(len(r),94)
  self.assertEqual(sum(x['stage4_pdf_figure_checked']=='True' for x in r),13)
  self.assertEqual(len(read_csv(self.out/'unresolved_reconciliation_queue_stage4.csv')),81)

 def test_07_six_internal_accounting_checks(self):
  r=read_csv(self.out/'internal_accounting_controls_stage4.csv')
  self.assertEqual(len(r),6)
  self.assertTrue(all(x['pass_internal_numeric_only']=='True' and x['pit_verified']=='False' for x in r))

 def test_08_bank_coverage(self):
  r=read_csv(self.out/'coverage_by_bank_stage4.csv')
  self.assertEqual(len(r),7)
  self.assertEqual(sum(int(x['document_reference_values_checked']) for x in r),13)
  self.assertEqual(sum(int(x['rows_with_date_metadata']) for x in r),1116)

 def test_09_summary_remains_blocked(self):
  self.assertEqual(self.summary['pit_status'],'BLOCKED')
  self.assertEqual(self.summary['raw_values_verified_for_pit'],0)
  self.assertEqual(self.summary['pit_eligible_rows'],0)

 def test_10_build_reproducible(self):
  before={p.name:p.read_bytes() for p in (ROOT/'outputs').glob('*.csv')}
  again=execute()
  after={p.name:p.read_bytes() for p in (ROOT/'outputs').glob('*.csv')}
  self.assertEqual(before,after)
  self.assertEqual(again['external_document_figures_checked'],13)

 def test_11_corrupted_raw_value_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   d=Path(temp)
   copytree(ROOT/'stage3_snapshot',d/'stage3_snapshot')
   copytree(ROOT/'evidence',d/'evidence')
   p=d/'stage3_snapshot'/'fundamental_research_metadata_stage3.csv'
   rows=read_csv(p)
   target=next(x for x in rows if x['ticker']=='TCB' and x['fiscal_period']=='2025-Q3' and x['item_code']=='BS_TOTAL_ASSETS')
   target['value']='1.0'
   with p.open('w',encoding='utf-8-sig',newline='') as fh:
    writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
   with self.assertRaisesRegex(ValueError,'Raw figure mismatch'):
    execute(d)

 def test_12_fraudulent_pit_flag_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   d=Path(temp)
   copytree(ROOT/'stage3_snapshot',d/'stage3_snapshot')
   copytree(ROOT/'evidence',d/'evidence')
   p=d/'stage3_snapshot'/'fundamental_research_metadata_stage3.csv'
   rows=read_csv(p);rows[0]['pit_eligible']='True'
   with p.open('w',encoding='utf-8-sig',newline='') as fh:
    writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
   with self.assertRaisesRegex(ValueError,'Upstream PIT gate'):
    execute(d)

if __name__=='__main__':unittest.main()

# Local engine-free integration test: substitute the Parquet reader/writer in-memory
# to exercise the join, all-row numeric checks, and automatic run directories.
# The genuine Parquet engine remains an explicit project-environment requirement.
class Stage4ApplyTests(unittest.TestCase):
 def test_13_apply_twice_creates_separate_runs_with_pit_closed(self):
  try:
   import pandas as pd
  except ImportError:
   self.skipTest('pandas unavailable: optional integration test')
  from unittest.mock import patch
  from apply_stage4_to_parquet import apply
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp)
   fake_source=base/'original_unverified.parquet'
   fake_source.write_bytes(b'PAR1STUB')
   audited=ROOT/'outputs'/'fundamental_research_stage4_EXPLORATORY_ONLY.csv'
   snap=ROOT/'stage3_snapshot'/'fundamental_research_metadata_stage3.csv'
   saved=[]
   def fake_parquet_read(path):
    return pd.read_csv(snap,encoding='utf-8-sig')
   def fake_parquet_write(frame, path, index=False):
    saved.append(frame.copy())
    Path(path).write_text('parquet adapter mocked - not a true parquet file',encoding='utf8')
   with patch.object(pd,'read_parquet',side_effect=fake_parquet_read),patch.object(pd.DataFrame,'to_parquet',fake_parquet_write):
    r1=apply(fake_source,audited,base/'runs')
    r2=apply(fake_source,audited,base/'runs')
   self.assertIn('run_001',r1['output']);self.assertIn('run_002',r2['output'])
   self.assertTrue(Path(r1['output']).is_file() and Path(r2['output']).is_file())
   self.assertEqual(len(saved),2)
   self.assertEqual(sum(bool(x) for x in saved[0]['stage4_document_reference_observation_id']),13)
   self.assertFalse(saved[0]['pit_eligible'].any())
   self.assertTrue(saved[0]['available_date'].isna().all())
