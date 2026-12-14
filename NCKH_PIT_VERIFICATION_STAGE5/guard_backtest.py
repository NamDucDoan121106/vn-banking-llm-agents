"""Guardrail for Stage5: never train/backtest directly with unverified Fundamentals."""
import argparse
from pathlib import Path
from pit_policy import read_csv, check_no_backtest

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Refuse research-stage Fundamental as model-ready PIT data')
    p.add_argument('--input',required=True,help='Stage5 research CSV')
    a=p.parse_args()
    data=read_csv(Path(a.input))
    check_no_backtest(data)
