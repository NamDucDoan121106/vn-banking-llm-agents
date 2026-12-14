# V6 validation

Validated in the artifact-building environment:

- Python bytecode compilation: PASS
- `test_period_requests`: PASS
- `test_vnd_conversion`: PASS
- `test_ytd_sum_not_q3_only`: PASS
- `test_incomplete_ytd_is_not_mismatch`: PASS

Command used:

```bash
python -m unittest discover -s tests -v
```

These are synthetic unit tests of the V6 transformation logic. They are not a substitute for running V6 against the user's actual Windows `.venv` and real Parquet file.
