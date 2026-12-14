import csv,json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
def read(name):
 with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
class TestStage3(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.reg=read('financial_disclosure_evidence_register_stage3.csv')
  cls.meta=read('fundamental_research_metadata_stage3.csv')
  cls.old=read('stage2_snapshot/financial_disclosure_evidence_register_stage2.csv')
  cls.summary=json.loads((ROOT/'execution_summary_stage3.json').read_text(encoding='utf8'))
 def test_keys_and_date_counts(self):
  self.assertEqual(len(self.reg),56)
  self.assertEqual(len(set((x['ticker'],x['fiscal_period']) for x in self.reg)),56)
  self.assertEqual(sum(bool(x['publication_date_evidence']) for x in self.old),23)
  self.assertEqual(sum(bool(x['publication_date_evidence']) for x in self.reg),31)
  self.assertEqual(len(read('new_official_evidence_stage3.csv')),8)
 def test_stage2_old_dates_preserved(self):
  old={(r['ticker'],r['fiscal_period']):r for r in self.old}
  for r in self.reg:
   k=(r['ticker'],r['fiscal_period'])
   if old[k]['publication_date_evidence']:
    self.assertEqual(r,old[k])
 def test_no_pit_promotion(self):
  self.assertTrue(all(r['pit_eligible']!='True' and r['value_verified']!='True' for r in self.reg))
  self.assertTrue(all(r['pit_eligible']=='False' and r['value_verified']=='False' and r['available_date']=='' for r in self.meta))
 def test_raw_row_count_and_keys(self):
  self.assertEqual(len(self.meta),2016)
  self.assertEqual(sum(bool(x['publication_date_evidence']) for x in self.meta),1116)
  self.assertEqual(len(set((r['ticker'],r['fiscal_period'],r['statement_type'],r['item_code']) for r in self.meta)),2016)
 def test_only_two_independent_sessions(self):
  self.assertEqual(sum(r['independent_exchange_session_status']=='CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER' for r in self.reg),2)
 def test_year_end_candidates_not_promoted(self):
  self.assertEqual(len(read('year_end_release_candidates_NOT_PROMOTED.csv')),2)
  self.assertTrue(all(r['publication_date_evidence']=='' for r in self.reg if r['ticker']=='TCB' and r['fiscal_period'] in ('2024-Q4','2025-Q4')))
 def test_reconciliation_triage(self):
  v=read('financial_value_reconciliation_TRIAGE_stage3.csv')
  self.assertEqual(len(v),94)
  self.assertEqual(sum(r['alignment_status']=='DIRECT_MATCH' for r in v),13)
  self.assertTrue(all(r['pit_source_value_verified']=='False' for r in v))
 def test_summary(self):
  self.assertEqual(self.summary['dated_stage3'],31)
  self.assertEqual(self.summary['remaining_undated'],25)
  self.assertEqual(self.summary['raw_rows_dated_stage3'],1116)
  self.assertEqual(self.summary['pit_status'],'BLOCKED')
if __name__=='__main__':unittest.main()
