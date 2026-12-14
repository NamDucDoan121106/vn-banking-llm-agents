import sys
from pathlib import Path
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finalize_financial_statement_reconciliation_v6 as v6

class V6LogicTests(unittest.TestCase):
    def test_period_requests(self):
        obs = pd.Series({"metric_code":"net_interest_income", "period_scope":"Q3_STANDALONE_2025"})
        self.assertEqual(v6.period_request(obs)[0:2], ("DIRECT_QUARTER", ["2025Q3"]))
        obs = pd.Series({"metric_code":"net_interest_income", "period_scope":"YTD_9M_2025"})
        self.assertEqual(v6.period_request(obs)[0:2], ("SUM_Q1_Q3", ["2025Q1", "2025Q2", "2025Q3"]))
        obs = pd.Series({"metric_code":"total_assets", "period_scope":"AS_OF_2025-09-30"})
        self.assertEqual(v6.period_request(obs)[0:2], ("DIRECT_SNAPSHOT", ["2025Q3"]))

    def test_vnd_conversion(self):
        value, method = v6.unit_to_vnd_million(1_500_000_000, "VNĐ")
        self.assertAlmostEqual(value, 1500.0)
        self.assertEqual(method, "VND_TO_MILLION")

    def test_ytd_sum_not_q3_only(self):
        fund = pd.DataFrame([
            {"ticker":"BID","fiscal_period":"2025-Q1","statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","value":100_000_000,"unit":"VNĐ"},
            {"ticker":"BID","fiscal_period":"2025-Q2","statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","value":200_000_000,"unit":"VNĐ"},
            {"ticker":"BID","fiscal_period":"2025-Q3","statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","value":300_000_000,"unit":"VNĐ"},
        ])
        catalog = pd.DataFrame([{"statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","unit":"VNĐ"}])
        f, c = v6.validate_inputs(fund, catalog)
        obs = pd.Series({"observation_id":"x","ticker":"BID","period":"2025Q3","report_basis":"CONSOLIDATED","metric_code":"net_interest_income","period_scope":"YTD_9M_2025","value":600,"unit":"VND_MILLION"})
        row = v6.evaluate_one(obs, f, c, 0.5)
        self.assertEqual(row["alignment_status"], "YTD_SUM_MATCH_CANDIDATE")
        self.assertAlmostEqual(row["raw_value_vnd_million"], 600.0)
        self.assertAlmostEqual(row["q3_raw_value_diagnostic_vnd_million"], 300.0)

    def test_incomplete_ytd_is_not_mismatch(self):
        fund = pd.DataFrame([
            {"ticker":"BID","fiscal_period":"2025-Q2","statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","value":200_000_000,"unit":"VNĐ"},
            {"ticker":"BID","fiscal_period":"2025-Q3","statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","value":300_000_000,"unit":"VNĐ"},
        ])
        catalog = pd.DataFrame([{"statement_type":"income","item_code":"IS_NET_INTEREST_INCOME","unit":"VNĐ"}])
        f, c = v6.validate_inputs(fund, catalog)
        obs = pd.Series({"observation_id":"x","ticker":"BID","period":"2025Q3","report_basis":"CONSOLIDATED","metric_code":"net_interest_income","period_scope":"YTD_9M_2025","value":600,"unit":"VND_MILLION"})
        row = v6.evaluate_one(obs, f, c, 0.5)
        self.assertEqual(row["alignment_status"], "INCOMPLETE_Q1_Q3_INPUTS_FOR_YTD")

if __name__ == "__main__":
    unittest.main()
