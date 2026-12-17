"""Visual Live AI Trading Replay: Interactive Standalone HTML5 Room + Terminal Replay CLI."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.exchange.paper_account import PaperAccountConfig, run_paper_account_simulation
from src.utils.paths import LOGS_DIR, OUTPUTS_DIR, RESEARCH_DATA_DIR, TABLES_DIR


def _load_traces_by_date(trace_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not trace_path.is_file():
        return by_date
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        ln = line.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            d = str(obj["as_of"])
            by_date[d].append(obj)
        except Exception:
            continue
    for d in by_date:
        by_date[d].sort(key=lambda x: str(x.get("ticker", "")))
    return by_date


def _build_strategy_frames(
    strategy_key: str,
    label: str,
    trace_path: Path,
    ledger_path: Path,
    eq_path: Path,
    close_lookup: Dict[tuple[str, str], float],
    bh_nav_by_date: Dict[str, float],
    reflection_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    traces_by_d = _load_traces_by_date(trace_path)
    dates = sorted(traces_by_d.keys())

    ledger_df = pd.read_csv(ledger_path) if ledger_path.is_file() else pd.DataFrame()
    eq_df = pd.read_csv(eq_path) if eq_path.is_file() else pd.DataFrame()
    eq_map = eq_df.set_index("date").to_dict(orient="index") if not eq_df.empty else {}

    # Track FIFO-like avg-cost positions cleanly cycle by cycle from executed ledger
    holdings: Dict[str, Dict[str, float]] = {}
    cum_fees = 0.0
    cum_realized = 0.0

    # Group trades by decision_date
    trades_by_dec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not ledger_df.empty:
        for _, r in ledger_df.iterrows():
            trades_by_dec[str(r["decision_date"])].append(r.to_dict())

    frames: List[Dict[str, Any]] = []
    for idx, d in enumerate(dates, start=1):
        day_snaps = traces_by_d[d]
        regime = day_snaps[0]["regime"]["regime"] if day_snaps else "UNKNOWN"
        cap = float(day_snaps[0]["regime"]["max_equity_exposure"]) if day_snaps else 1.0

        cycle_trades = trades_by_dec.get(d, [])
        exec_date = str(cycle_trades[0]["exec_date"]) if cycle_trades else d

        for tr in cycle_trades:
            t = str(tr["ticker"])
            side = str(tr["side"])
            sh = float(tr["shares"])
            gross = float(tr["gross_vnd"])
            fee = float(tr["fee_vnd"])
            rpnl = float(tr["trade_realized_pnl_vnd"])
            cum_fees += fee
            cum_realized += rpnl

            if t not in holdings:
                holdings[t] = {"shares": 0.0, "cost_vnd": 0.0}
            if side == "BUY":
                holdings[t]["shares"] += sh
                holdings[t]["cost_vnd"] += gross
            elif side == "SELL":
                prev_sh = holdings[t]["shares"]
                if prev_sh > 0:
                    sell_ratio = min(1.0, sh / prev_sh)
                    holdings[t]["cost_vnd"] *= (1.0 - sell_ratio)
                    holdings[t]["shares"] = max(0.0, prev_sh - sh)

        mark_date = exec_date if exec_date in eq_map else d
        eq_row = eq_map.get(mark_date) or eq_map.get(d) or {}
        nav = float(eq_row.get("nav_vnd", 500_000_000.0))
        cash = float(eq_row.get("cash_vnd", 500_000_000.0))
        stock_val = float(eq_row.get("stock_value_vnd", 0.0))
        ret_pct = (nav / 500_000_000.0 - 1.0) * 100.0
        dd_pct = float(eq_row.get("drawdown_pct", 0.0))
        bh_nav = float(bh_nav_by_date.get(mark_date, bh_nav_by_date.get(d, 500_000_000.0)))

        pos_list = []
        for t in sorted(holdings.keys()):
            sh = holdings[t]["shares"]
            if sh < 1:
                continue
            avg_c = holdings[t]["cost_vnd"] / sh
            px = close_lookup.get((mark_date, t), close_lookup.get((d, t), avg_c))
            val = sh * px
            pos_list.append({
                "t": t,
                "sh": int(round(sh)),
                "avg": round(avg_c, 0),
                "px": round(px, 0),
                "val": round(val, 0),
                "upnl": round(val - holdings[t]["cost_vnd"], 0),
            })

        council = []
        for s in day_snaps:
            t = str(s["ticker"])
            council.append({
                "t": t,
                "px": round(close_lookup.get((d, t), 0.0), 0),
                "tech": round(float(s["technical"]["score"]), 2),
                "fund": round(float(s["fundamental"]["score"]), 2),
                "fpit": str(s["fundamental"]["pit_status"]) == "VERIFIED_PIT",
                "news": round(float(s["news"]["score"]), 2),
                "js": round(float(s["judge"]["target_score"]), 3),
                "act": str(s["judge"]["action"]),
                "rat": str(s["judge"]["rationale"]),
            })
        council.sort(key=lambda x: x["js"], reverse=True)

        # Match active Playbook rules at decision date `d`
        active_rules: List[str] = []
        if reflection_history:
            for rh in reflection_history:
                if str(rh.get("reflected_on", "")) <= d:
                    active_rules = list(rh.get("rules", []))

        frames.append({
            "idx": idx,
            "date": d,
            "exec_date": exec_date,
            "regime": regime,
            "cap": cap,
            "nav": round(nav, 0),
            "bh_nav": round(bh_nav, 0),
            "cash": round(cash, 0),
            "stock_val": round(stock_val, 0),
            "pnl": round(nav - 500_000_000.0, 0),
            "ret_pct": round(ret_pct, 2),
            "dd_pct": round(dd_pct, 2),
            "cum_fees": round(cum_fees, 0),
            "council": council,
            "trades": [
                {
                    "side": str(tr["side"]),
                    "t": str(tr["ticker"]),
                    "sh": int(tr["shares"]),
                    "vwap": round(float(tr["fill_vwap_vnd"]), 0),
                    "slip": round(float(tr["slippage_bps"]), 1),
                    "fee": round(float(tr["fee_vnd"]), 0),
                    "rpnl": round(float(tr["trade_realized_pnl_vnd"]), 0),
                }
                for tr in cycle_trades
            ],
            "positions": pos_list,
            "rules": active_rules,
        })

    return {
        "key": strategy_key,
        "label": label,
        "frames": frames,
    }


def _prepare_replay_payload(
    paper_dir: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
    tech_path: Optional[Path] = None,
    mem_path: Optional[Path] = None,
) -> Dict[str, Any]:
    p_dir = Path(paper_dir) if paper_dir else (OUTPUTS_DIR / "paper_trading")
    l_dir = Path(logs_dir) if logs_dir else LOGS_DIR
    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    m_path = Path(mem_path) if mem_path else (OUTPUTS_DIR / "memory" / "self_learning_bot_memory.json")

    tech = pd.read_parquet(src_tech, columns=["date", "ticker", "Open", "High", "Low", "Close", "Volume", "VNI_Close"])
    tech["date_str"] = pd.to_datetime(tech["date"]).dt.strftime("%Y-%m-%d")
    close_lookup: Dict[tuple[str, str], float] = {
        (r.date_str, str(r.ticker)): float(r.Close) * 1000.0
        for r in tech.itertuples(index=False)
    }

    # Buy&Hold curve on 500M VND across the exact same window
    bh_nav_by_date: Dict[str, float] = {}
    eq_main = p_dir / "daily_equity_curve.csv"
    start_d = pd.read_csv(eq_main)["date"].iloc[0] if eq_main.is_file() else "2025-07-22"
    mkt_sub = tech[tech["date_str"] >= start_d].copy()
    mkt_sub["date"] = pd.to_datetime(mkt_sub["date"]).dt.normalize()
    all_t = sorted(mkt_sub["ticker"].unique().tolist())
    sig_bh = pd.DataFrame([{"date": pd.to_datetime(start_d), "ticker": t, "target_weight": 1.0 / len(all_t)} for t in all_t])
    res_bh = run_paper_account_simulation(mkt_sub, sig_bh, config=PaperAccountConfig("BH", 500_000_000.0))
    bh_nav_by_date = dict(zip(res_bh.daily_equity_df["date"], res_bh.daily_equity_df["nav_vnd"]))

    ref_hist: List[Dict[str, Any]] = []
    if m_path.is_file():
        mem_json = json.loads(m_path.read_text(encoding="utf-8"))
        ref_hist = mem_json.get("reflection_history", [])

    strategies: Dict[str, Any] = {}
    if (l_dir / "multi_agent_traces_m5_llm_v2_pit31.jsonl").is_file() and (p_dir / "trade_ledger_v2_pit31.csv").is_file():
        strategies["v2_pit31"] = _build_strategy_frames(
            strategy_key="v2_pit31",
            label="Acc3: 5-Agent LLM v2_pit31 (537.3M VND, +7.47%)",
            trace_path=l_dir / "multi_agent_traces_m5_llm_v2_pit31.jsonl",
            ledger_path=p_dir / "trade_ledger_v2_pit31.csv",
            eq_path=p_dir / "daily_equity_curve_v2_pit31.csv",
            close_lookup=close_lookup,
            bh_nav_by_date=bh_nav_by_date,
        )
    if (l_dir / "self_learning_bot_traces.jsonl").is_file() and (p_dir / "trade_ledger.csv").is_file():
        strategies["m6_self_learning"] = _build_strategy_frames(
            strategy_key="m6_self_learning",
            label="Acc4: Self-Learning M6 (510.8M VND, -91.8% tokens)",
            trace_path=l_dir / "self_learning_bot_traces.jsonl",
            ledger_path=p_dir / "trade_ledger.csv",
            eq_path=p_dir / "daily_equity_curve.csv",
            close_lookup=close_lookup,
            bh_nav_by_date=bh_nav_by_date,
            reflection_history=ref_hist,
        )

    return {"strategies": strategies}


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>HOSE AI Trading Room — Live Replay</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --green:#2ea043; --red:#f85149; --amber:#d29922; --blue:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; padding:18px; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1400px; margin:0 auto; display:flex; flex-direction:column; gap:14px; }
  .top { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 18px; }
  h1 { margin:0; font-size:18px; font-weight:700; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  button, select { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; font-size:13px; }
  button:hover { border-color:var(--blue); }
  button.primary { background:#238636; border-color:#2ea043; font-weight:600; }
  input[type=range] { width:200px; accent-color:var(--blue); }
  .kpis { display:grid; grid-template-columns:repeat(6, minmax(150px, 1fr)); gap:10px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 14px; }
  .kpi .lbl { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
  .kpi .val { font-size:17px; font-weight:700; margin-top:4px; }
  .pos { color:#3fb950; } .neg { color:#f85149; } .neu { color:var(--amber); }
  .badge { display:inline-block; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:700; }
  .b-BUY { background:rgba(46,160,67,.2); color:#3fb950; border:1px solid #2ea043; }
  .b-REDUCE { background:rgba(248,81,73,.2); color:#f85149; border:1px solid #f85149; }
  .b-HOLD { background:rgba(139,148,158,.15); color:#8b949e; border:1px solid #484f58; }
  .grid { display:grid; grid-template-columns:1.35fr 1fr; gap:14px; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .panel h2 { margin:0 0 10px 0; font-size:14px; color:var(--blue); text-transform:uppercase; letter-spacing:.04em; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { padding:6px 7px; border-bottom:1px solid #21262d; text-align:left; vertical-align:top; }
  th { color:var(--muted); font-weight:600; font-size:11px; }
  .num { text-align:right; font-variant-numeric: tabular-nums; }
  .rat { font-size:11.5px; color:#c9d1d9; line-height:1.35; max-width:340px; }
  .rule { background:#0d1117; border-left:3px solid var(--amber); padding:6px 10px; margin:5px 0; font-size:12px; border-radius:0 6px 6px 0; }
  svg { width:100%; height:230px; display:block; }
  @media (max-width: 1050px) { .grid { grid-template-columns:1fr; } .kpis { grid-template-columns:repeat(2, 1fr); } }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1>HOSE AI Multi-Agent Trading Room (Tài khoản 500 Triệu VND)</h1>
      <div style="font-size:12px;color:#8b949e;margin-top:2px;">Xem trực tiếp AI phân tích 7 cổ phiếu ngân hàng, quản trị rủi ro Regime & khớp lệnh sổ lệnh HOSE từng kỳ OOS</div>
    </div>
    <div class="controls">
      <select id="stratSel"></select>
      <button id="prevBtn">⏮ Prev</button>
      <button id="playBtn" class="primary">▶ Play</button>
      <button id="nextBtn">⏭ Next</button>
      <button id="resetBtn">↺ Reset</button>
      <select id="speedSel">
        <option value="1400">0.5x</option>
        <option value="800" selected>1x</option>
        <option value="400">2x</option>
        <option value="180">4x</option>
      </select>
      <input type="range" id="scrubber" min="0" max="59" value="0"/>
      <span id="cycleLbl" style="font-size:13px;font-weight:600;min-width:64px;">1 / 60</span>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Ngày quyết định → Khớp</div><div class="val" id="kDate">-</div></div>
    <div class="kpi"><div class="lbl">Market Regime (Cap)</div><div class="val" id="kRegime">-</div></div>
    <div class="kpi"><div class="lbl">Tổng Tài sản (NAV)</div><div class="val" id="kNav">-</div></div>
    <div class="kpi"><div class="lbl">Lãi / Lỗ Ròng</div><div class="val" id="kPnl">-</div></div>
    <div class="kpi"><div class="lbl">Tiền mặt / Cổ phiếu</div><div class="val" id="kSplit" style="font-size:14px;">-</div></div>
    <div class="kpi"><div class="lbl">Tổng phí đã trả</div><div class="val" id="kFees">-</div></div>
  </div>

  <div class="panel">
    <h2>Đường Cong Tài Sản Thực Tế (500 Triệu VND Ban Đầu)</h2>
    <svg id="chart" viewBox="0 0 960 230"></svg>
  </div>

  <div class="grid">
    <div class="panel">
      <h2>Hội Đồng 5 Tác Tử & Lý Luận AI Trong Phiên (<span id="cDate"></span>)</h2>
      <table>
        <thead><tr><th>Mã</th><th class="num">Giá ĐC</th><th class="num">Tech</th><th class="num">Fund</th><th class="num">News</th><th class="num">Judge</th><th>Lệnh</th><th>Lý luận giải trình AI</th></tr></thead>
        <tbody id="councilBody"></tbody>
      </table>
    </div>
    <div style="display:flex;flex-direction:column;gap:14px;">
      <div class="panel">
        <h2>Lệnh Thực Thi Sổ Lệnh HOSE (Phiên khớp <span id="eDate"></span>)</h2>
        <table>
          <thead><tr><th>Lệnh</th><th>Mã</th><th class="num">KL</th><th class="num">Giá Khớp</th><th class="num">Slip</th><th class="num">Phí</th><th class="num">Lãi Chốt</th></tr></thead>
          <tbody id="tradesBody"></tbody>
        </table>
      </div>
      <div class="panel">
        <h2>Danh Mục Cổ Phiếu Đang Nắm Giữ</h2>
        <table>
          <thead><tr><th>Mã</th><th class="num">KL</th><th class="num">Giá Vốn</th><th class="num">Thị Giá</th><th class="num">Giá Trị</th><th class="num">Lãi Mở</th></tr></thead>
          <tbody id="posBody"></tbody>
        </table>
      </div>
      <div class="panel" id="rulesPanel" style="display:none;">
        <h2>Playbook Bot Tự Học Tại Thời Điểm Này (Causal Memory)</h2>
        <div id="rulesBody"></div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const keys = Object.keys(DATA.strategies);
let curKey = keys[0];
let idx = 0;
let timer = null;

const stratSel = document.getElementById('stratSel');
keys.forEach(k => {
  const o = document.createElement('option');
  o.value = k; o.textContent = DATA.strategies[k].label;
  stratSel.appendChild(o);
});
const fmtVND = n => Math.round(n).toLocaleString('en-US') + ' ₫';
const fmtSigned = n => (n >= 0 ? '+' : '') + Math.round(n).toLocaleString('en-US') + ' ₫';

function drawChart(frames, curIdx) {
  const svg = document.getElementById('chart');
  const W = 960, H = 230, padL = 62, padR = 16, padT = 16, padB = 24;
  const vals = frames.flatMap(f => [f.nav, f.bh_nav, 500000000]);
  const mn = Math.min(...vals) * 0.985, mx = Math.max(...vals) * 1.015;
  const xPos = i => padL + (i / Math.max(1, frames.length - 1)) * (W - padL - padR);
  const yPos = v => padT + (1 - (v - mn) / Math.max(1, mx - mn)) * (H - padT - padB);

  const sub = frames.slice(0, curIdx + 1);
  const pathOf = arr => arr.map((p, i) => (i ? 'L' : 'M') + xPos(i).toFixed(1) + ',' + yPos(p).toFixed(1)).join(' ');
  const botPath = pathOf(sub.map(f => f.nav));
  const bhPath = pathOf(sub.map(f => f.bh_nav));
  const y500 = yPos(500000000).toFixed(1);
  const cx = xPos(curIdx).toFixed(1);
  const cy = yPos(frames[curIdx].nav).toFixed(1);

  svg.innerHTML = `
    <line x1="${padL}" y1="${y500}" x2="${W-padR}" y2="${y500}" stroke="#484f58" stroke-dasharray="5,5" stroke-width="1"/>
    <text x="${W-padR-4}" y="${Number(y500)-5}" fill="#8b949e" font-size="11" text-anchor="end">Vốn gốc 500M</text>
    <text x="8" y="${padT+8}" fill="#8b949e" font-size="11">${(mx/1e6).toFixed(0)}M</text>
    <text x="8" y="${H-padB}" fill="#8b949e" font-size="11">${(mn/1e6).toFixed(0)}M</text>
    <path d="${bhPath}" fill="none" stroke="#8b949e" stroke-width="1.6" stroke-dasharray="4,3"/>
    <path d="${botPath}" fill="none" stroke="#3fb950" stroke-width="2.5"/>
    <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${H-padB}" stroke="#58a6ff" stroke-width="1" opacity="0.65"/>
    <circle cx="${cx}" cy="${cy}" r="5" fill="#3fb950" stroke="#fff" stroke-width="1.5"/>
    <text x="${padL+10}" y="${padT+12}" fill="#3fb950" font-size="11">● AI Bot NAV</text>
    <text x="${padL+110}" y="${padT+12}" fill="#8b949e" font-size="11">--- Buy&amp;Hold 7 Banks</text>
  `;
}

function render() {
  const frames = DATA.strategies[curKey].frames;
  if (!frames.length) return;
  idx = Math.max(0, Math.min(idx, frames.length - 1));
  const f = frames[idx];

  document.getElementById('scrubber').max = frames.length - 1;
  document.getElementById('scrubber').value = idx;
  document.getElementById('cycleLbl').textContent = `${f.idx} / ${frames.length}`;
  document.getElementById('kDate').textContent = `${f.date} → ${f.exec_date}`;
  document.getElementById('cDate').textContent = f.date;
  document.getElementById('eDate').textContent = f.exec_date;

  const rCol = f.regime === 'BULL_CALM' ? 'pos' : (f.regime === 'BEAR_STRESS' ? 'neg' : 'neu');
  document.getElementById('kRegime').innerHTML = `<span class="${rCol}">${f.regime}</span> (${Math.round(f.cap*100)}%)`;
  document.getElementById('kNav').textContent = fmtVND(f.nav);
  document.getElementById('kPnl').innerHTML = `<span class="${f.pnl >= 0 ? 'pos' : 'neg'}">${fmtSigned(f.pnl)} (${f.ret_pct >= 0 ? '+' : ''}${f.ret_pct.toFixed(2)}%)</span>`;
  document.getElementById('kSplit').textContent = `${(f.cash/1e6).toFixed(1)}M / ${(f.stock_val/1e6).toFixed(1)}M`;
  document.getElementById('kFees').textContent = fmtVND(f.cum_fees);

  drawChart(frames, idx);

  document.getElementById('councilBody').innerHTML = f.council.map(c => `
    <tr>
      <td><b>${c.t}</b></td>
      <td class="num">${c.px.toLocaleString('en-US')}</td>
      <td class="num ${c.tech>=0?'pos':'neg'}">${c.tech>=0?'+':''}${c.tech.toFixed(2)}</td>
      <td class="num">${c.fpit ? (c.fund>=0?'+':'')+c.fund.toFixed(2) : '<span style="color:#6e7681">-</span>'}</td>
      <td class="num">${c.news!==0 ? (c.news>=0?'+':'')+c.news.toFixed(2) : '<span style="color:#6e7681">0</span>'}</td>
      <td class="num"><b>${c.js>=0?'+':''}${c.js.toFixed(3)}</b></td>
      <td><span class="badge b-${c.act}">${c.act}</span></td>
      <td class="rat">${c.rat}</td>
    </tr>`).join('');

  document.getElementById('tradesBody').innerHTML = f.trades.length ? f.trades.map(t => `
    <tr>
      <td><span class="badge b-${t.side==='BUY'?'BUY':'REDUCE'}">${t.side}</span></td>
      <td><b>${t.t}</b></td>
      <td class="num">${t.sh.toLocaleString('en-US')}</td>
      <td class="num">${t.vwap.toLocaleString('en-US')}</td>
      <td class="num">${t.slip.toFixed(1)} bps</td>
      <td class="num">${fmtVND(t.fee)}</td>
      <td class="num ${t.rpnl>=0?'pos':'neg'}">${fmtSigned(t.rpnl)}</td>
    </tr>`).join('') : `<tr><td colspan="7" style="color:#8b949e;text-align:center;">Không phát sinh giao dịch (Hysteresis giữ danh mục ổn định)</td></tr>`;

  document.getElementById('posBody').innerHTML = f.positions.length ? f.positions.map(p => `
    <tr>
      <td><b>${p.t}</b></td>
      <td class="num">${p.sh.toLocaleString('en-US')}</td>
      <td class="num">${p.avg.toLocaleString('en-US')}</td>
      <td class="num">${p.px.toLocaleString('en-US')}</td>
      <td class="num">${(p.val/1e6).toFixed(1)}M</td>
      <td class="num ${p.upnl>=0?'pos':'neg'}">${fmtSigned(p.upnl)}</td>
    </tr>`).join('') : `<tr><td colspan="6" style="color:#8b949e;text-align:center;">100% Tiền mặt</td></tr>`;

  const rp = document.getElementById('rulesPanel');
  if (f.rules && f.rules.length) {
    rp.style.display = 'block';
    document.getElementById('rulesBody').innerHTML = f.rules.map((r, i) => `<div class="rule"><b>R${i+1}:</b> ${r}</div>`).join('');
  } else {
    rp.style.display = 'none';
  }
}

function togglePlay() {
  const btn = document.getElementById('playBtn');
  if (timer) { clearInterval(timer); timer = null; btn.textContent = '▶ Play'; return; }
  btn.textContent = '⏸ Pause';
  const step = () => {
    const frames = DATA.strategies[curKey].frames;
    if (idx >= frames.length - 1) { togglePlay(); return; }
    idx++; render();
  };
  timer = setInterval(step, Number(document.getElementById('speedSel').value));
}

stratSel.onchange = e => { curKey = e.target.value; idx = 0; render(); };
document.getElementById('playBtn').onclick = togglePlay;
document.getElementById('prevBtn').onclick = () => { if (timer) togglePlay(); idx--; render(); };
document.getElementById('nextBtn').onclick = () => { if (timer) togglePlay(); idx++; render(); };
document.getElementById('resetBtn').onclick = () => { if (timer) togglePlay(); idx = 0; render(); };
document.getElementById('scrubber').oninput = e => { if (timer) togglePlay(); idx = Number(e.target.value); render(); };
document.getElementById('speedSel').onchange = () => { if (timer) { togglePlay(); togglePlay(); } };
render();
</script>
</body>
</html>
"""


def build_live_trading_replay_html(
    out_path: Optional[Path] = None,
    paper_dir: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
    tech_path: Optional[Path] = None,
    mem_path: Optional[Path] = None,
) -> Path:
    """Build standalone interactive HTML5 Trading Room (`ai_trading_live_replay.html`)."""
    payload = _prepare_replay_payload(paper_dir=paper_dir, logs_dir=logs_dir, tech_path=tech_path, mem_path=mem_path)
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)
    target = Path(out_path) if out_path else (OUTPUTS_DIR / "paper_trading" / "ai_trading_live_replay.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def print_terminal_live_replay(
    strategy: str = "v2_pit31",
    n_cycles: int = 5,
    delay_sec: float = 0.0,
) -> None:
    """Print step-by-step live AI Council reasoning & executed HOSE fills to stdout."""
    payload = _prepare_replay_payload()
    strat = payload["strategies"].get(strategy) or next(iter(payload["strategies"].values()))
    frames = strat["frames"][-n_cycles:]

    print(f"\n=== LIVE AI TRADING REPLAY ({strat['label']}) — LAST {len(frames)} CYCLES ===")
    for f in frames:
        print(
            f"\n[Kỳ {f['idx']}/{len(strat['frames'])}] Quyết định: {f['date']} -> Khớp: {f['exec_date']} | "
            f"Regime: {f['regime']} (Cap {int(f['cap']*100)}%) | "
            f"NAV: {f['nav']:,.0f} VND ({f['ret_pct']:+.2f}%) | Cash: {f['cash']:,.0f} VND"
        )
        print("  Top 3 xep hang Hội đồng AI:")
        for c in f["council"][:3]:
            pit_tag = f"Fund={c['fund']:+.2f}" if c["fpit"] else "Fund=N/A"
            print(
                f"    - {c['t']} ({c['px']:,.0f} VND) | {c['act']:6s} (Judge={c['js']:+.3f}, "
                f"Tech={c['tech']:+.2f}, {pit_tag}, News={c['news']:+.2f}): {c['rat']}"
            )
        if f["trades"]:
            print("  Lệnh khớp thực tế trên Sổ lệnh HOSE:")
            for tr in f["trades"]:
                print(
                    f"    * {tr['side']:4s} {tr['t']} | {tr['sh']:5,d} cp @ {tr['vwap']:,.0f} VND "
                    f"(Slip={tr['slip']:.1f} bps, Fee={tr['fee']:,.0f}, RealizedPnL={tr['rpnl']:+,.0f} VND)"
                )
        else:
            print("  Lệnh khớp: [HOLD — Hysteresis giữ nguyên danh mục tránh tốn phí]")
        if f["rules"]:
            print(f"  Playbook Tự học đang áp dụng: R1={f['rules'][0]}")
        if delay_sec > 0:
            time.sleep(delay_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & replay Live HOSE AI Trading Room.")
    parser.add_argument("--strategy", choices=["v2_pit31", "m6_self_learning"], default="v2_pit31")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args()

    html_p = build_live_trading_replay_html()
    print(f"Saved Interactive Live Trading Replay HTML -> {html_p}")
    print_terminal_live_replay(strategy=args.strategy, n_cycles=args.cycles, delay_sec=args.delay)


if __name__ == "__main__":
    main()
