#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local Windows runner for the NCKH V2 Multimodal Experiment (Technical + PIT Fundamental + Local Ollama).

Implements the exact methodology from mainNCKH_v2.ipynb cleanly for local execution:
- Loads OHLCV for 7 banks from data/research/{TICKER}.parquet
- Loads Point-in-Time fundamentals from data/research/banking_features_pit_final_v12.parquet
- Computes 11 technical features & verifies zero look-ahead (`assert_no_lookahead`)
- Merges PIT fundamentals via merge_asof(..., direction="backward") with zero future-median leakage
- Evaluates Majority, Momentum, RF (tech-only), RF (multimodal), and LLM (qwen2.5:3b) on `val`
- Computes 80% volatility-scaled next-session price bands on `val` and `test`
- Generates next-session live reports for VCB and all 7 tickers
- Freezes configuration (RUN_TEST = False; never touches `test` split with LLM)
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = ROOT_DIR / "data" / "research"
OUT_DIR = ROOT_DIR / "outputs" / "nckh_v2_local"
CACHE_DIR = OUT_DIR / "llm_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]
H = 5
SPLITS = {
    "train": ("2020-01-01", "2024-12-31"),
    "val": ("2025-01-01", "2025-12-31"),
    "test": ("2026-01-01", "2026-09-30"),
}
CLASSES = ["Down", "Sideways", "Up"]
SEED = 42
MODEL = "qwen2.5:3b"
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_TICKERS = ["VCB"]
HOSE_LIMIT = 0.07

TECH_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ma5_gap", "ma20_gap", "ma50_gap",
    "rsi_14", "macd_hist_pct", "atr_pct", "vol_ratio", "rv_20d",
]
FUND_FEATURES = [
    "roa_ttm", "roe_ttm", "nim_ttm", "equity_to_assets", "ldr_proxy", "credit_growth_qoq",
]
ALL_FEATURES = TECH_FEATURES + FUND_FEATURES
MULTI_FEATURES = ALL_FEATURES + ["has_fundamental"]
FEATURES = TECH_FEATURES


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV dataframe to lowercase columns and normalized DatetimeIndex named date."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    date_col = next((c for c in ("time", "date", "datetime", "trading_date") if c in df.columns), None)
    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Không tìm thấy cột ngày. Các cột hiện có: {list(df.columns)}")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    need = ["open", "high", "low", "close", "volume"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Thiếu cột {miss}. Các cột hiện có: {list(df.columns)}")
    df = df[need].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["close"])


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 11 strictly causal technical features at market close t."""
    c, v = df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)
    f["ret_1d"] = c.pct_change()
    f["ret_5d"] = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    for n in (5, 20, 50):
        f[f"ma{n}_gap"] = c / c.rolling(n).mean() - 1
    f["rsi_14"] = _rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    f["macd_hist_pct"] = (macd - sig) / c
    f["atr_pct"] = _atr(df) / c
    f["vol_ratio"] = v / v.rolling(20).mean()
    f["rv_20d"] = f["ret_1d"].rolling(20).std()
    return f[FEATURES]


def assert_no_lookahead(df: pd.DataFrame, n_checks: int = 8, seed: int = 0) -> bool:
    """Verify features computed on prefix [:k+1] match full-series features at index k."""
    full = compute_features(df)
    rng = np.random.default_rng(seed)
    cuts = rng.choice(
        np.arange(120, len(df) - 1),
        size=min(n_checks, max(len(df) - 121, 1)),
        replace=False,
    )
    for k in cuts:
        part = compute_features(df.iloc[: k + 1]).iloc[-1]
        ref = full.iloc[k]
        if not np.allclose(
            part.values.astype(float),
            ref.values.astype(float),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-12,
        ):
            raise AssertionError(f"Phát hiện look-ahead tại {df.index[k].date()}")
    return True


def forward_return(close: pd.Series, h: int = H) -> pd.Series:
    return close.shift(-h) / close - 1


def fit_theta(fwd_train: pd.Series, k: float = 0.5) -> float:
    return float(k * np.nanstd(fwd_train))


def to_label(fwd: pd.Series, theta: float) -> pd.Series:
    out = pd.Series("Sideways", index=fwd.index, dtype=object)
    out[fwd > theta] = "Up"
    out[fwd < -theta] = "Down"
    out[fwd.isna()] = np.nan
    return out


def build_panel(dfs: dict[str, pd.DataFrame], df_fund: pd.DataFrame, h: int = H) -> pd.DataFrame:
    """Merge technical indicators with Point-in-Time banking fundamentals without future leakage."""
    parts = []
    for sym, df in dfs.items():
        f = compute_features(df).copy()
        f = f.reset_index(drop=True)
        f["date"] = pd.to_datetime(df.index).normalize()
        f["close"] = df["close"].values
        f["ticker"] = sym
        f["fwd"] = forward_return(df["close"], h).values
        f["label_end"] = pd.Series(df.index, index=df.index).shift(-h).values

        sub_f = df_fund[df_fund["ticker"] == sym].copy().sort_values("available_date")
        fund_cols = ["available_date", "fiscal_period", "financial_leverage"] + FUND_FEATURES
        f_merged = pd.merge_asof(
            f.sort_values("date"),
            sub_f[fund_cols],
            left_on="date",
            right_on="available_date",
            direction="backward",
        )
        f_merged["has_fundamental"] = f_merged["fiscal_period"].notna().astype(int)
        matched = f_merged.dropna(subset=["available_date"])
        assert (matched["available_date"] <= matched["date"]).all(), f"PIT leakage detected in {sym}"
        parts.append(f_merged)

    res = pd.concat(parts, ignore_index=True)
    return res.sort_values(["ticker", "date"]).reset_index(drop=True)


def assign_split(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["split"] = None
    for name, (a, b) in SPLITS.items():
        m = (p["date"] >= a) & (p["date"] <= b) & (p["label_end"].notna()) & (p["label_end"] <= b)
        p.loc[m, "split"] = name
    return p.dropna(subset=["split"] + TECH_FEATURES + ["fwd"])


def decision_dates(p: pd.DataFrame, split: str, h: int = H) -> pd.DataFrame:
    sub = p[p["split"] == split].sort_values(["ticker", "date"])
    return pd.concat([g.iloc[::h] for _, g in sub.groupby("ticker")], ignore_index=True)


def metrics(y_true, y_pred) -> dict:
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
    }


def bootstrap_ci(df: pd.DataFrame, col_pred: str = "pred", n_boot: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    groups = {d: g for d, g in df.groupby("date")}
    keys = list(groups.keys())
    accs, f1s = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        s = pd.concat([groups[keys[i]] for i in pick])
        accs.append(accuracy_score(s["y"], s[col_pred]))
        f1s.append(f1_score(s["y"], s[col_pred], labels=CLASSES, average="macro", zero_division=0))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(accs), q(f1s)


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    a_ok, b_ok = (pred_a == y).values, (pred_b == y).values
    n01 = int(((~a_ok) & b_ok).sum())
    n10 = int((a_ok & (~b_ok)).sum())
    if n01 + n10 == 0:
        return {"a_only": n10, "b_only": n01, "p_value": 1.0}
    return {
        "a_only": n10,
        "b_only": n01,
        "p_value": float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue),
    }


def majority_baseline(train_labels: pd.Series) -> str:
    return str(train_labels.value_counts().idxmax())


def momentum_baseline(ret_5d: np.ndarray, theta: float) -> np.ndarray:
    return np.where(ret_5d > theta, "Up", np.where(ret_5d < -theta, "Down", "Sideways"))


def fit_rf(train_df: pd.DataFrame, features: list[str], seed: int = SEED) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(train_df[features].fillna(0.0).values, train_df["y"].values)
    return rf


def summarize(df: pd.DataFrame, methods: list[str], n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    for m in methods:
        t = df.dropna(subset=[m])
        mt = metrics(t["y"], t[m])
        (a_lo, a_hi), (f_lo, f_hi) = bootstrap_ci(t.assign(pred=t[m]), n_boot=n_boot)
        rows.append(
            {
                "method": m,
                "n": mt["n"],
                "Accuracy": round(mt["acc"], 3),
                "Acc 95% CI": f"[{a_lo:.2f}, {a_hi:.2f}]",
                "Macro-F1": round(mt["macro_f1"], 3),
                "F1 95% CI": f"[{f_lo:.2f}, {f_hi:.2f}]",
                "acc_raw": mt["acc"],
                "acc_ci": [round(a_lo, 4), round(a_hi, 4)],
                "macro_f1_raw": mt["macro_f1"],
                "f1_ci": [round(f_lo, 4), round(f_hi, 4)],
            }
        )
    return pd.DataFrame(rows).set_index("method")


LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "trend": {"type": "string", "enum": ["Up", "Down", "Sideways"]},
        "confidence": {"type": "string", "enum": ["Low", "Medium", "High"]},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["trend", "confidence", "evidence"],
}

SYSTEM_PROMPT = (
    "You are a quantitative and fundamental equity research analyst specializing in Vietnamese HOSE banking stocks. "
    "Classify the direction of the stock over the NEXT 5 trading sessions using BOTH the technical momentum indicators "
    "and officially disclosed banking financial fundamentals provided. "
    "You do NOT forecast prices or volumes. Do not invent facts, news or numbers. "
    "Cite at most 3 short pieces of evidence, quoting specific indicators (both technical and fundamental) and their exact given values. "
    "Choose Sideways when signals conflict or are weak. Output JSON only."
)


def build_user_prompt(ticker: str, row, hist_rets: list[float], theta: float, priors: dict[str, float]) -> str:
    pr = ", ".join(f"{k}={priors[k]*100:.0f}%" for k in CLASSES)
    ind = "\n".join(
        [
            f"- return_1d: {row['ret_1d']*100:+.2f}%",
            f"- return_5d: {row['ret_5d']*100:+.2f}%",
            f"- return_20d: {row['ret_20d']*100:+.2f}%",
            f"- price_vs_MA5: {row['ma5_gap']*100:+.2f}%",
            f"- price_vs_MA20: {row['ma20_gap']*100:+.2f}%",
            f"- price_vs_MA50: {row['ma50_gap']*100:+.2f}%",
            f"- RSI14: {row['rsi_14']:.1f}",
            f"- MACD_histogram_pct_of_price: {row['macd_hist_pct']*100:+.3f}%",
            f"- ATR14_pct_of_price: {row['atr_pct']*100:.2f}%",
            f"- volume_vs_20d_avg: {row['vol_ratio']:.2f}x",
            f"- realized_volatility_20d_daily: {row['rv_20d']*100:.2f}%",
        ]
    )
    raw_period = row.get("fiscal_period")
    p_str = raw_period if pd.notna(raw_period) else "N/A"
    lev = row.get("financial_leverage")
    lev_str = f"{float(lev):.1f}x" if pd.notna(lev) else "N/A"
    fund_lines = [
        f"- Officially_Disclosed_BCTC_Period: {p_str}",
        f"- ROA_TTM: {row['roa_ttm']*100:.2f}%" if pd.notna(row.get("roa_ttm")) else "- ROA_TTM: N/A",
        f"- ROE_TTM: {row['roe_ttm']*100:.2f}%" if pd.notna(row.get("roe_ttm")) else "- ROE_TTM: N/A",
        f"- NIM_TTM: {row['nim_ttm']*100:.2f}%" if pd.notna(row.get("nim_ttm")) else "- NIM_TTM: N/A",
        f"- Equity_to_Assets: {row['equity_to_assets']*100:.2f}% (Financial Leverage: {lev_str})"
        if pd.notna(row.get("equity_to_assets"))
        else "- Equity_to_Assets: N/A",
        f"- LDR_Proxy: {row['ldr_proxy']*100:.1f}%" if pd.notna(row.get("ldr_proxy")) else "- LDR_Proxy: N/A",
        f"- Credit_Growth_QoQ: {row['credit_growth_qoq']*100:+.2f}%"
        if pd.notna(row.get("credit_growth_qoq"))
        else "- Credit_Growth_QoQ: N/A",
    ]
    fund = "\n".join(fund_lines)
    last10 = ", ".join(f"{x:+.2f}" for x in hist_rets)
    return (
        f"Ticker: {ticker} (HOSE). Decision at the close of the latest session.\n"
        f"Class definition for the next 5 sessions' return: Up if > +{theta*100:.2f}%, "
        f"Down if < -{theta*100:.2f}%, otherwise Sideways.\n"
        f"Historical base rates (training period): {pr}.\n\n"
        f"Technical Indicators (computed from market data up to the latest close):\n{ind}\n\n"
        f"Point-in-Time Banking Fundamentals (officially available before decision date):\n{fund}\n\n"
        f"Last 10 daily returns in % (oldest to newest): {last10}\n\n"
        "Return JSON with keys trend (Up|Down|Sideways), confidence (Low|Medium|High), evidence (list of up to 3 strings referencing technical and fundamental metrics)."
    )


def validate_llm_output(obj) -> list[str]:
    errs = []
    if not isinstance(obj, dict):
        return ["không phải object JSON"]
    if obj.get("trend") not in ("Up", "Down", "Sideways"):
        errs.append("trend không hợp lệ")
    if obj.get("confidence") not in ("Low", "Medium", "High"):
        errs.append("confidence không hợp lệ")
    ev = obj.get("evidence")
    if not isinstance(ev, list) or len(ev) > 3 or not all(isinstance(e, str) and len(e) <= 300 for e in ev):
        errs.append("evidence không hợp lệ")
    return errs


def _payload(system: str, user: str, model: str, seed: int) -> dict:
    return {
        "model": model,
        "stream": False,
        "format": LLM_SCHEMA,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": seed, "num_ctx": 4096, "num_predict": 300},
    }


def llm_classify(user_prompt: str, cache_dir: Path, system: str = SYSTEM_PROMPT, model: str = MODEL, seed: int = SEED, retries: int = 2):
    payload = _payload(system, user_prompt, model, seed)
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    cp = Path(cache_dir) / f"{key}.json"
    if cp.exists():
        obj = json.loads(cp.read_text(encoding="utf-8"))
        return obj, validate_llm_output(obj), True
    last_errs = ["chưa gọi"]
    for _ in range(retries + 1):
        try:
            resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=180).json()
            obj = json.loads(resp["message"]["content"])
            last_errs = validate_llm_output(obj)
            if not last_errs:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
                return obj, [], False
        except Exception as e:
            last_errs = [f"lỗi gọi/parse: {type(e).__name__}: {e}"]
            time.sleep(1)
    return None, last_errs, False


def current_fingerprint() -> str:
    dummy = pd.Series({f: 0.01 for f in TECH_FEATURES})
    blob = (
        SYSTEM_PROMPT
        + build_user_prompt("XXX", dummy, [0.0] * 10, 0.0123, {k: 1 / 3 for k in CLASSES})
        + json.dumps(LLM_SCHEMA, sort_keys=True)
        + MODEL
        + str(SEED)
        + str(H)
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def run_llm(sub: pd.DataFrame, dfs: dict[str, pd.DataFrame], theta: float, priors: dict[str, float]) -> pd.DataFrame:
    out_pred, out_conf, out_evid = [], [], []
    cached_hits = 0
    for idx, (_, r) in enumerate(sub.iterrows(), start=1):
        d = dfs[r["ticker"]]
        i = d.index.get_loc(r["date"])
        hist = (d["close"].pct_change().iloc[i - 9 : i + 1] * 100).tolist()
        o, e, from_cache = llm_classify(build_user_prompt(r["ticker"], r, hist, theta, priors), CACHE_DIR)
        if from_cache:
            cached_hits += 1
        out_pred.append(o["trend"] if o else None)
        out_conf.append(o["confidence"] if o else None)
        out_evid.append(" | ".join(o["evidence"]) if o else "; ".join(e))
        if idx % 10 == 0 or idx == len(sub):
            print(f"  LLM progress: {idx}/{len(sub)} (cache hits: {cached_hits})", flush=True)
    sub = sub.copy()
    sub["llm"], sub["llm_conf"], sub["llm_evidence"] = out_pred, out_conf, out_evid
    sub["llm_invalid"] = sub["llm"].isna()
    sub["llm"] = sub["llm"].fillna("Sideways")
    return sub


def fit_band_quantiles(dfs: dict[str, pd.DataFrame], q=(0.10, 0.90)) -> tuple[float, float]:
    zs = []
    for _, df in dfs.items():
        f = compute_features(df)
        nxt = df["close"].pct_change().shift(-1)
        z = (nxt / f["rv_20d"]).dropna()
        a, b = SPLITS["train"]
        zs.append(z[(z.index >= a) & (z.index <= b)])
    z = pd.concat(zs).replace([np.inf, -np.inf], np.nan).dropna()
    return float(z.quantile(q[0])), float(z.quantile(q[1]))


def next_day_band(last_close: float, rv_20d: float, zq: tuple[float, float]) -> tuple[float, float]:
    lo = last_close * (1 + zq[0] * rv_20d)
    hi = last_close * (1 + zq[1] * rv_20d)
    floor, ceil = last_close * (1 - HOSE_LIMIT), last_close * (1 + HOSE_LIMIT)
    return max(lo, floor), min(hi, ceil)


def band_coverage(dfs: dict[str, pd.DataFrame], zq: tuple[float, float], split: str):
    a, b = SPLITS[split]
    inside, widths = [], []
    for _, df in dfs.items():
        f = compute_features(df)
        nxt = df["close"].shift(-1)
        for t in df.index[(df.index >= a) & (df.index <= b)]:
            if pd.isna(nxt.loc[t]) or pd.isna(f.loc[t, "rv_20d"]):
                continue
            lo, hi = next_day_band(df.loc[t, "close"], f.loc[t, "rv_20d"], zq)
            inside.append(lo <= nxt.loc[t] <= hi)
            widths.append((hi - lo) / df.loc[t, "close"])
    return float(np.mean(inside)), float(np.mean(widths)), len(inside)


def next_session_date(last_date) -> pd.Timestamp:
    return (pd.Timestamp(last_date) + pd.offsets.BDay(1)).normalize()


def live_report(ticker: str, df: pd.DataFrame, df_fund_pit: pd.DataFrame, theta: float, zq: tuple[float, float], priors: dict[str, float]) -> dict:
    f = compute_features(df)
    row = f.iloc[-1].to_dict()
    sub_f = df_fund_pit[df_fund_pit["ticker"] == ticker].sort_values("available_date")
    if len(sub_f) > 0:
        last_fund = sub_f.iloc[-1]
        for c in FUND_FEATURES:
            row[c] = last_fund.get(c, np.nan)
        row["fiscal_period"] = last_fund.get("fiscal_period", "N/A")
        row["financial_leverage"] = last_fund.get("financial_leverage", np.nan)

    last_date, last_close = df.index[-1], float(df["close"].iloc[-1])
    target = next_session_date(last_date)
    assert target > last_date
    hist = (df["close"].pct_change().iloc[-10:] * 100).tolist()
    prompt = build_user_prompt(ticker, row, hist, theta, priors)
    obj, errs, _ = llm_classify(prompt, CACHE_DIR)
    lo, hi = next_day_band(last_close, float(row["rv_20d"]), zq)
    return {
        "ticker": ticker,
        "data_last_date": str(last_date.date()),
        "target_date": str(target.date()),
        "previous_close": round(last_close, 2),
        "fundamental_summary": {
            "latest_bctc": row.get("fiscal_period", "N/A"),
            "roa_ttm": round(float(row.get("roa_ttm", 0)) * 100, 2) if pd.notna(row.get("roa_ttm")) else None,
            "roe_ttm": round(float(row.get("roe_ttm", 0)) * 100, 2) if pd.notna(row.get("roe_ttm")) else None,
            "nim_ttm": round(float(row.get("nim_ttm", 0)) * 100, 2) if pd.notna(row.get("nim_ttm")) else None,
            "credit_growth_qoq": round(float(row.get("credit_growth_qoq", 0)) * 100, 2)
            if pd.notna(row.get("credit_growth_qoq"))
            else None,
        },
        "trend_5_sessions": obj["trend"] if obj else None,
        "confidence": obj["confidence"] if obj else None,
        "evidence": obj["evidence"] if obj else [],
        "next_day_close_band_80pct": [round(lo, 2), round(hi, 2)],
        "hose_limits": [round(last_close * (1 - HOSE_LIMIT), 2), round(last_close * (1 + HOSE_LIMIT), 2)],
        "llm_valid": obj is not None,
        "llm_errors": errs,
    }


def df_to_md(df: pd.DataFrame) -> str:
    cols = [df.index.name or "index"] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for idx, r in df.iterrows():
        vals = [str(idx)] + [str(r[c]) for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    t0 = time.time()
    print("=== 1. Load OHLCV & PIT Fundamentals ===")
    dfs = {}
    for sym in TICKERS:
        p = RESEARCH_DIR / f"{sym}.parquet"
        dfs[sym] = normalize_ohlcv(pd.read_parquet(p))
        assert_no_lookahead(dfs[sym])
        print(f"  {sym}: {len(dfs[sym])} rows | {dfs[sym].index.min().date()} -> {dfs[sym].index.max().date()} | lookahead=PASS")

    fund_path = RESEARCH_DIR / "banking_features_pit_final_v12.parquet"
    df_fund_pit = pd.read_parquet(fund_path)
    df_fund_pit["available_date"] = pd.to_datetime(df_fund_pit["available_date"]).dt.normalize()
    print(f"  PIT Fundamental V12: {len(df_fund_pit)} rows loaded.")

    print("\n=== 2. Build Panel & Temporal Splits ===")
    panel = assign_split(build_panel(dfs, df_fund_pit, h=H))
    theta = fit_theta(panel.loc[panel["split"] == "train", "fwd"])
    panel["y"] = to_label(panel["fwd"], theta)
    priors = (
        panel.loc[panel["split"] == "train", "y"]
        .value_counts(normalize=True)
        .reindex(CLASSES)
        .fillna(0)
        .to_dict()
    )
    print(f"  theta = ±{theta*100:.2f}% / {H} sessions | train priors = { {k: round(v, 3) for k, v in priors.items()} }")

    split_fund_counts = {
        sp: int(panel.loc[panel["split"] == sp, "has_fundamental"].sum())
        for sp in ["train", "val", "test"]
    }
    split_total_counts = {
        sp: int((panel["split"] == sp).sum())
        for sp in ["train", "val", "test"]
    }
    print(f"  Split rows total: {split_total_counts}")
    print(f"  Split rows with real PIT fundamentals: {split_fund_counts}")
    if split_fund_counts["train"] == 0:
        print("  [Note] train (2020-2024) has 0 real PIT fundamental rows because VNStock Community covers 8 quarters starting 2024-Q4 (available Feb 2025).")

    print("\n=== 3. Baselines on Validation (All 7 Tickers) ===")
    train_df = panel[panel["split"] == "train"]
    maj = majority_baseline(train_df["y"])
    rf_tech = fit_rf(train_df, features=TECH_FEATURES)
    rf_multi = fit_rf(train_df, features=MULTI_FEATURES)

    def baseline_frame(split: str) -> pd.DataFrame:
        dec = decision_dates(panel, split).copy()
        dec["majority"] = maj
        dec["momentum"] = momentum_baseline(dec["ret_5d"].values, theta)
        dec["rf_tech"] = rf_tech.predict(dec[TECH_FEATURES].fillna(0.0).values)
        dec["rf_multi"] = rf_multi.predict(dec[MULTI_FEATURES].fillna(0.0).values)
        dec["rf"] = dec["rf_multi"]
        return dec

    val_base = baseline_frame("val")
    val_all7_summary = summarize(val_base, ["majority", "momentum", "rf_tech", "rf_multi"])
    print(val_all7_summary[["n", "Accuracy", "Acc 95% CI", "Macro-F1", "F1 95% CI"]])

    print("\n=== 4. Ollama Probe & LLM Evaluation on Validation (VCB) ===")
    probe_row = panel[panel["ticker"] == "VCB"].iloc[-1]
    probe_prompt = build_user_prompt("VCB", probe_row, [0.1] * 10, theta, priors)
    probe_obj, probe_errs, _ = llm_classify(probe_prompt, CACHE_DIR)
    print("  Probe result:", probe_obj, "| errs:", probe_errs)
    assert not probe_errs, f"LLM probe failed: {probe_errs}"

    val_vcb = val_base[val_base["ticker"].isin(LLM_TICKERS)].copy()
    val_llm = run_llm(val_vcb, dfs, theta, priors)
    val_llm_csv = OUT_DIR / f"llm_val_{MODEL.replace(':', '_')}.csv"
    val_llm.to_csv(val_llm_csv, index=False, encoding="utf-8-sig")

    invalid_rate = float(val_llm["llm_invalid"].mean())
    val_vcb_summary = summarize(val_llm, ["majority", "momentum", "rf_tech", "rf_multi", "llm"])
    print(f"  [val VCB] n={len(val_llm)} | invalid_rate={invalid_rate:.1%}")
    print(val_vcb_summary[["n", "Accuracy", "Acc 95% CI", "Macro-F1", "F1 95% CI"]])

    mcnemar_results = {}
    for b in ["momentum", "rf_tech", "rf_multi", "majority"]:
        mcnemar_results[b] = mcnemar_exact(val_llm["y"], val_llm["llm"], val_llm[b])
        print(f"  McNemar LLM vs {b:9s}: {mcnemar_results[b]}")

    momentum_agree = float((val_llm["llm"] == val_llm["momentum"]).mean())
    pred_dist = val_llm["llm"].value_counts(normalize=True).round(4).to_dict()
    cm = confusion_matrix(val_llm["y"], val_llm["llm"], labels=CLASSES)
    cm_df = pd.DataFrame(cm, index=[f"true:{c}" for c in CLASSES], columns=[f"llm:{c}" for c in CLASSES])
    conf_cal = (
        val_llm.groupby("llm_conf", dropna=False)
        .apply(lambda g: pd.Series({"n": int(len(g)), "accuracy": round(float((g["y"] == g["llm"]).mean()), 3)}), include_groups=False)
        .to_dict(orient="index")
    )

    print("\n=== 5. Volatility Price Band Coverage & Live Reports ===")
    zq = fit_band_quantiles(dfs)
    cov_val = band_coverage(dfs, zq, "val")
    cov_test = band_coverage(dfs, zq, "test")
    print(f"  zq(10%, 90%) = ({zq[0]:.3f}, {zq[1]:.3f})")
    print(f"  val  coverage: {cov_val[0]:.1%} | avg_width: {cov_val[1]:.2%} | n={cov_val[2]}")
    print(f"  test coverage: {cov_test[0]:.1%} | avg_width: {cov_test[1]:.2%} | n={cov_test[2]}")

    live_reports = {}
    for sym in TICKERS:
        live_reports[sym] = live_report(sym, dfs[sym], df_fund_pit, theta, zq, priors)
    (OUT_DIR / "live_reports_all7.json").write_text(json.dumps(live_reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print("  VCB live report:", json.dumps(live_reports["VCB"], indent=2, ensure_ascii=False))

    print("\n=== 6. Freeze Config (RUN_TEST = False) ===")
    RUN_TEST = False
    frozen = {
        "theta": theta,
        "zq": list(zq),
        "priors": priors,
        "model": MODEL,
        "seed": SEED,
        "H": H,
        "splits": SPLITS,
        "fingerprint": current_fingerprint(),
        "run_test_executed": RUN_TEST,
        "frozen_at": pd.Timestamp.now().isoformat(),
    }
    (OUT_DIR / "frozen_config.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics_payload = {
        "theta": theta,
        "priors": priors,
        "split_total_counts": split_total_counts,
        "split_fund_counts": split_fund_counts,
        "val_all7_baselines": val_all7_summary[["n", "acc_raw", "acc_ci", "macro_f1_raw", "f1_ci"]].to_dict(orient="index"),
        "val_vcb_comparison": val_vcb_summary[["n", "acc_raw", "acc_ci", "macro_f1_raw", "f1_ci"]].to_dict(orient="index"),
        "llm_invalid_rate": invalid_rate,
        "mcnemar": mcnemar_results,
        "momentum_agreement": momentum_agree,
        "llm_prediction_distribution": pred_dist,
        "confusion_matrix": cm_df.to_dict(),
        "confidence_calibration": conf_cal,
        "band_quantiles": list(zq),
        "band_coverage": {
            "val": {"coverage": cov_val[0], "avg_width": cov_val[1], "n": cov_val[2]},
            "test": {"coverage": cov_test[0], "avg_width": cov_test[1], "n": cov_test[2]},
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# NCKH V2 Local Experiment Summary (Technical + PIT Fundamental V12 + Ollama qwen2.5:3b)",
        "",
        f"- **Model**: `{MODEL}` (Ollama local, `temperature=0`, `seed={SEED}`)",
        f"- **Horizon**: `H={H}` sessions | **theta (train)**: `±{theta*100:.2f}%`",
        f"- **Elapsed time**: `{metrics_payload['elapsed_seconds']}s`",
        f"- **PIT Split Coverage (rows with real BCTC)**: `train={split_fund_counts['train']}/{split_total_counts['train']}`, `val={split_fund_counts['val']}/{split_total_counts['val']}`, `test={split_fund_counts['test']}/{split_total_counts['test']}`",
        "",
        "> Note: `train` (2020–2024) has 0 real PIT fundamental rows because VNStock Community provides 8 quarters starting `2024-Q4` (available Feb 2025).",
        "",
        "## 1. Validation Baselines — All 7 Tickers",
        df_to_md(val_all7_summary[["n", "Accuracy", "Acc 95% CI", "Macro-F1", "F1 95% CI"]]),
        "",
        f"## 2. Validation Comparison — VCB (`n={len(val_llm)}`, invalid rate `{invalid_rate:.1%}`)",
        df_to_md(val_vcb_summary[["n", "Accuracy", "Acc 95% CI", "Macro-F1", "F1 95% CI"]]),
        "",
        f"- **LLM vs momentum agreement**: `{momentum_agree:.1%}`",
        f"- **LLM prediction distribution**: `{pred_dist}`",
        "",
        "### McNemar Exact Tests (VCB val)",
        *[f"- LLM vs `{k}`: a_only={v['a_only']}, b_only={v['b_only']}, p={v['p_value']:.4f}" for k, v in mcnemar_results.items()],
        "",
        "### Confusion Matrix (VCB val)",
        df_to_md(cm_df),
        "",
        "## 3. 80% Volatility Price Band Coverage",
        f"- Quantiles `(10%, 90%)`: `({zq[0]:.3f}, {zq[1]:.3f})`",
        f"- `val`: coverage `{cov_val[0]:.1%}`, avg width `{cov_val[1]:.2%}` (`n={cov_val[2]}`)",
        f"- `test`: coverage `{cov_test[0]:.1%}`, avg width `{cov_test[1]:.2%}` (`n={cov_test[2]}`)",
        "",
        "## 4. Next-Session Live Reports (All 7 Tickers)",
        "| Ticker | Last Date | Target Date | Prev Close | Latest BCTC | ROA TTM | ROE TTM | NIM TTM | Credit QoQ | Trend (5d) | Conf | 80% Band |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sym, rep in live_reports.items():
        fs = rep["fundamental_summary"]
        md.append(
            f"| {sym} | {rep['data_last_date']} | {rep['target_date']} | {rep['previous_close']} | {fs['latest_bctc']} | "
            f"{fs['roa_ttm']}% | {fs['roe_ttm']}% | {fs['nim_ttm']}% | {fs['credit_growth_qoq']}% | "
            f"**{rep['trend_5_sessions']}** | {rep['confidence']} | {rep['next_day_close_band_80pct']} |"
        )
    md.extend(["", f"## 5. Test Freeze Status", f"- `RUN_TEST = {RUN_TEST}` (test split NOT touched by LLM)", f"- `fingerprint`: `{frozen['fingerprint']}`"])
    (OUT_DIR / "run_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n✓ Hoàn tất toàn bộ pipeline thí nghiệm cục bộ sau {metrics_payload['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
