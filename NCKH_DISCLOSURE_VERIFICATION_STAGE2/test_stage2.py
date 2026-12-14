import unittest
from pathlib import Path
import pandas as pd

class VerifyStage2(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.root=Path(__file__).parent
  cls.r=pd.read_csv(cls.root/'financial_disclosure_evidence_register_stage2.csv',keep_default_na=False)
 def test_complete_keys(self):
  self.assertEqual(len(self.r),56)
  self.assertFalse(self.r.duplicated(['ticker','fiscal_period']).any())
 def test_count(self): self.assertEqual(int(self.r.publication_date_evidence.ne('').sum()),23)
 def test_nov2(self):
  x=self.r[(self.r.fiscal_period=='2026-Q3') & (self.r.ticker.isin(['BID','MBB']))]
  self.assertEqual(set(x.model_first_session_conservative),{'2026-11-02'})
  self.assertTrue(x.independent_exchange_session_status.eq('CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER').all())
 def test_no_pit_promotion(self): self.assertFalse(self.r.pit_eligible.astype(str).str.lower().eq('true').any())
 def test_audited_not_quarter_release(self):
  r=self.r[(self.r.ticker=='VPB') & (self.r.fiscal_period=='2024-Q4')].iloc[0]
  self.assertEqual(r.publication_date_evidence,'')
 def test_holidays_not_inferred(self):
  r=self.r[(self.r.ticker=='VCB') & (self.r.fiscal_period=='2024-Q4')].iloc[0]
  self.assertEqual(r.model_first_session_conservative,'2025-02-03')
  self.assertNotEqual(r.independent_exchange_session_status,'CONFIRMED_OBSERVED_TRADE_EXTERNAL_PROVIDER')

if __name__=='__main__':unittest.main()
