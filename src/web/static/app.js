const state = {
  dashboard: null,
  selectedTicker: null,
  chartDays: 90,
  chartSeries: [],
  detailReqSeq: 0,
  chatHistory: [],
  newsTimer: null,
  lastSyncedAt: null,
};

const BANK_COLORS = [
  "#10b981",
  "#38bdf8",
  "#f59e0b",
  "#a78bfa",
  "#ec4899",
  "#14b8a6",
  "#fb923c",
];

const els = {
  capitalInput: document.getElementById("capitalInput"),
  riskSelect: document.getElementById("riskSelect"),
  p0GuardToggle: document.getElementById("p0GuardToggle"),
  applyCfgBtn: document.getElementById("applyCfgBtn"),
  syncBtn: document.getElementById("syncBtn"),
  autoSyncPill: document.getElementById("autoSyncPill"),
  autoSyncText: document.getElementById("autoSyncText"),
  syncMeta: document.getElementById("syncMeta"),
  statusToast: document.getElementById("statusToast"),
  kpiDate: document.getElementById("kpiDate"),
  kpiSource: document.getElementById("kpiSource"),
  kpiCorpus: document.getElementById("kpiCorpus"),
  kpiRegime: document.getElementById("kpiRegime"),
  kpiVniStats: document.getElementById("kpiVniStats"),
  kpiBctcCoverage: document.getElementById("kpiBctcCoverage"),
  kpiInvested: document.getElementById("kpiInvested"),
  allocMiniBar: document.getElementById("allocMiniBar"),
  kpiCashReserve: document.getElementById("kpiCashReserve"),
  kpiTopPick: document.getElementById("kpiTopPick"),
  kpiTopPickSub: document.getElementById("kpiTopPickSub"),
  sourcesSummaryChips: document.getElementById("sourcesSummaryChips"),
  allocCapHint: document.getElementById("allocCapHint"),
  allocVisualBar: document.getElementById("allocVisualBar"),
  allocLegend: document.getElementById("allocLegend"),
  banksBody: document.getElementById("banksBody"),
  detailChartTitle: document.getElementById("detailChartTitle"),
  detailPriceBadge: document.getElementById("detailPriceBadge"),
  priceChart: document.getElementById("priceChart"),
  chartTooltip: document.getElementById("chartTooltip"),
  detailAgentTitle: document.getElementById("detailAgentTitle"),
  detailActionBadge: document.getElementById("detailActionBadge"),
  agentBars: document.getElementById("agentBars"),
  detailRationale: document.getElementById("detailRationale"),
  detailDebateVeto: document.getElementById("detailDebateVeto"),
  detailTickerNews: document.getElementById("detailTickerNews"),
  newsTickerFilter: document.getElementById("newsTickerFilter"),
  newsSourceFilter: document.getElementById("newsSourceFilter"),
  newsMatFilter: document.getElementById("newsMatFilter"),
  newsSearchInput: document.getElementById("newsSearchInput"),
  newsTotalHint: document.getElementById("newsTotalHint"),
  newsFeedList: document.getElementById("newsFeedList"),
  digestHeadlineHint: document.getElementById("digestHeadlineHint"),
  digestDaysSelect: document.getElementById("digestDaysSelect"),
  digestModeSelect: document.getElementById("digestModeSelect"),
  digestRefreshBtn: document.getElementById("digestRefreshBtn"),
  digestPushConfigBtn: document.getElementById("digestPushConfigBtn"),
  digestSendMobileBtn: document.getElementById("digestSendMobileBtn"),
  digestPushDrawer: document.getElementById("digestPushDrawer"),
  webNtfyTopic: document.getElementById("webNtfyTopic"),
  webTgToken: document.getElementById("webTgToken"),
  webTgChatId: document.getElementById("webTgChatId"),
  webAutoPushCheck: document.getElementById("webAutoPushCheck"),
  webPushStatus: document.getElementById("webPushStatus"),
  webPreviewPushBtn: document.getElementById("webPreviewPushBtn"),
  webPushPreviewBox: document.getElementById("webPushPreviewBox"),
  webSavePushBtn: document.getElementById("webSavePushBtn"),
  digestStacksGrid: document.getElementById("digestStacksGrid"),
  bctcBody: document.getElementById("bctcBody"),
  bctcHistoryTicker: document.getElementById("bctcHistoryTicker"),
  bctcHistoryHint: document.getElementById("bctcHistoryHint"),
  bctcHistoryBody: document.getElementById("bctcHistoryBody"),
  eventsTickerFilter: document.getElementById("eventsTickerFilter"),
  eventsTotalHint: document.getElementById("eventsTotalHint"),
  eventsBody: document.getElementById("eventsBody"),
  playbookList: document.getElementById("playbookList"),
  chatFab: document.getElementById("chatFab"),
  chatPopover: document.getElementById("chatPopover"),
  chatCloseBtn: document.getElementById("chatCloseBtn"),
  useLlmToggle: document.getElementById("useLlmToggle"),
  chatMessages: document.getElementById("chatMessages"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  chatSendBtn: document.getElementById("chatSendBtn"),
  disclaimerFooter: document.getElementById("disclaimerFooter"),
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(raw) {
  try {
    const u = new URL(String(raw || ""), window.location.origin);
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : "#";
  } catch {
    return "#";
  }
}

function fmtVnd(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
  return `${Math.round(Number(v)).toLocaleString("en-US")} VND`;
}

function fmtPct(v, digits = 2, signed = false) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
  const num = Number(v) * 100;
  const sign = signed && num > 0 ? "+" : "";
  return `${sign}${num.toFixed(digits)}%`;
}

function fmtShortTime(isoStr) {
  if (!isoStr) return "—";
  const s = String(isoStr);
  return s.length >= 16 ? s.slice(11, 16) : s;
}

function showToast(text, isError = false) {
  els.statusToast.textContent = text;
  els.statusToast.style.borderColor = isError ? "var(--accent-sell)" : "var(--accent-info)";
  els.statusToast.classList.remove("hidden");
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => els.statusToast.classList.add("hidden"), 6000);
}

function actionLabel(act) {
  if (act === "BUY") return `<span class="badge badge-BUY">▲ BUY</span>`;
  if (act === "REDUCE") return `<span class="badge badge-REDUCE">▼ REDUCE</span>`;
  return `<span class="badge badge-HOLD">◆ HOLD</span>`;
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || data.message || `HTTP ${res.status}`);
  return data;
}

function updateAutoSyncPill(autoSync, fallbackSyncedAt = "") {
  const syncInfo = autoSync || {};
  const isRunning = Boolean(syncInfo.running);
  els.autoSyncPill.classList.toggle("syncing", isRunning);
  els.syncBtn.classList.toggle("spinning", isRunning);
  els.syncBtn.disabled = isRunning;

  if (isRunning) {
    els.autoSyncText.textContent = "Đang tự động thu thập đa nguồn...";
    els.syncMeta.textContent = "CafeF · Vietstock · VnExpress · BCTC";
    return;
  }

  const lastAt = syncInfo.last_sync_at || fallbackSyncedAt;
  const nextAt = syncInfo.next_sync_at;
  const intervalMin = syncInfo.interval_minutes || 30;
  els.autoSyncText.textContent = syncInfo.enabled
    ? `Bot tự đồng bộ (${intervalMin}p/lần)`
    : "Bot tự động đồng bộ";
  const lastShort = lastAt ? lastAt.slice(0, 16).replace("T", " ") : "Chưa đồng bộ";
  const nextTxt = nextAt ? ` · Kế tiếp ${fmtShortTime(nextAt)}` : "";
  els.syncMeta.textContent = `Cập nhật: ${lastShort}${nextTxt}`;

  const sources = syncInfo.sources || [];
  if (sources.length) {
    els.sourcesSummaryChips.innerHTML = sources
      .map((src) => `<span class="src-tag">${esc(src)}</span>`)
      .join("");
  }
}

function renderKpis(d) {
  const reg = d.regime || {};
  const alloc = d.allocation_summary || {};
  const man = d.manifest || {};
  const ohlcv = man.ohlcv || {};
  const news = man.news || {};
  const fund = man.fundamentals || {};
  const banks = d.banks || [];

  updateAutoSyncPill(d.auto_sync, d.synced_at);

  els.kpiDate.textContent = d.as_of || "N/A";
  els.kpiSource.textContent = d.data_source_mode === "live"
    ? "Nguồn: Live Đa Nguồn + BCTC PIT"
    : "Nguồn: Dữ liệu nghiên cứu BM02";
  els.kpiCorpus.textContent = `${(ohlcv.total_rows || 0).toLocaleString("en-US")} giá · ${(news.total_live_news_rows || 0).toLocaleString("en-US")} tin`;

  els.kpiRegime.textContent = `${reg.name || "N/A"} (${reg.adjusted_max_exposure_pct ?? 0}% Cap)`;
  els.kpiVniStats.textContent = `VNI ${reg.vni_close ?? "—"} · Mom20 ${fmtPct(reg.vni_momentum_20d, 2, true)} · P0 ${reg.p0_guard_enabled ? "Bật" : "Tắt"} (${reg.p0_vol_target_cap_pct ?? 0}%)`;
  const fSpan = fund.first_quarter && fund.latest_quarter ? ` (${fund.first_quarter}→${fund.latest_quarter})` : "";
  els.kpiBctcCoverage.textContent = `BCTC: ${fund.eligible_rows ?? 0}/${fund.total_rows ?? 56} kỳ PIT${fSpan}`;

  const invPct = Number(alloc.invested_pct ?? 0);
  els.kpiInvested.textContent = `${invPct.toFixed(2)}% (${fmtVnd(alloc.invested_vnd)})`;
  els.allocMiniBar.style.width = `${Math.max(0, Math.min(100, invPct))}%`;
  els.kpiCashReserve.textContent = `Tiền mặt giữ: ${alloc.cash_pct ?? 0}% (${fmtVnd(alloc.cash_reserve_vnd)})`;

  if (banks.length) {
    const top1 = banks[0];
    els.kpiTopPick.innerHTML = `${esc(top1.ticker)} · ${actionLabel(top1.action)}`;
    els.kpiTopPickSub.textContent = top1.target_shares > 0
      ? `Đề xuất ${Number(top1.target_shares).toLocaleString("en-US")} cp (${top1.actual_weight_pct}% NAV) · Judge ${Number(top1.judge_score).toFixed(3)}`
      : `Judge ${Number(top1.judge_score).toFixed(3)} · Chờ xác nhận giải ngân`;
  } else {
    els.kpiTopPick.textContent = "—";
    els.kpiTopPickSub.textContent = "Chưa có dữ liệu";
  }

  if (d.disclaimer) els.disclaimerFooter.textContent = d.disclaimer;
}

function renderAllocationBar(d) {
  const banks = d.banks || [];
  const alloc = d.allocation_summary || {};
  const reg = d.regime || {};
  const picks = banks.filter((b) => Number(b.actual_weight_pct) > 0);
  const cashPct = Math.max(0, Number(alloc.cash_pct ?? 100));

  els.allocCapHint.textContent = `Trần cổ phiếu hiện tại: ${reg.adjusted_max_exposure_pct ?? 0}% · Chọn ${picks.length}/${alloc.top_k ?? 3} mã`;

  const segs = picks.map((b, i) => ({
    label: `${b.ticker} (${Number(b.actual_weight_pct).toFixed(1)}%)`,
    pct: Number(b.actual_weight_pct),
    color: BANK_COLORS[i % BANK_COLORS.length],
  }));
  segs.push({
    label: `Tiền mặt (${cashPct.toFixed(1)}%)`,
    pct: cashPct,
    color: "#2b3a52",
  });

  els.allocVisualBar.innerHTML = segs
    .map((s) => `<div class="alloc-seg" style="width:${s.pct.toFixed(2)}%;background:${s.color}" title="${esc(s.label)}"></div>`)
    .join("");

  els.allocLegend.innerHTML = segs
    .map((s) => `<span class="alloc-leg-item"><i class="alloc-swatch" style="background:${s.color}"></i>${esc(s.label)}</span>`)
    .join("");
}

function renderBanksTable(d) {
  const banks = d.banks || [];
  if (!banks.length) {
    els.banksBody.innerHTML = `<tr><td colspan="11" class="empty-cell">Không có dữ liệu cổ phiếu.</td></tr>`;
    return;
  }
  if (!state.selectedTicker || !banks.some((b) => b.ticker === state.selectedTicker)) {
    state.selectedTicker = banks[0].ticker;
  }

  els.banksBody.innerHTML = banks.map((b) => {
    const r1Cls = (b.ret_1d || 0) >= 0 ? "pos" : "neg";
    const m5Cls = (b.momentum_5d || 0) >= 0 ? "pos" : "neg";
    const jCls = b.judge_score >= 0.06 ? "pos" : (b.judge_score <= -0.10 ? "neg" : "neu");
    const selCls = b.ticker === state.selectedTicker ? " selected" : "";
    const wPct = Number(b.actual_weight_pct || 0);
    const barW = Math.min(100, wPct * 2);
    return `
      <tr class="bank-row${selCls}" data-ticker="${esc(b.ticker)}" tabindex="0" role="button" aria-label="Xem chi tiết ${esc(b.ticker)}">
        <td>${b.rank}</td>
        <td><strong>${esc(b.ticker)}</strong></td>
        <td class="num">${Number(b.close_vnd || 0).toLocaleString("en-US")}</td>
        <td class="num ${r1Cls}">${fmtPct(b.ret_1d, 2, true)}</td>
        <td class="num ${m5Cls}">${fmtPct(b.momentum_5d, 2, true)}</td>
        <td class="num">${b.rsi_14 !== null ? Number(b.rsi_14).toFixed(1) : "N/A"}</td>
        <td class="num ${jCls}"><strong>${Number(b.judge_score).toFixed(3)}</strong></td>
        <td>${actionLabel(b.action)}</td>
        <td class="num"><span class="mini-w-bar"><span class="mini-w-fill" style="width:${barW.toFixed(0)}%"></span></span><strong>${wPct.toFixed(1)}%</strong></td>
        <td class="num">${Number(b.target_shares).toLocaleString("en-US")}</td>
        <td class="num">${fmtVnd(b.est_order_vnd)}</td>
      </tr>
    `;
  }).join("");

  els.banksBody.querySelectorAll(".bank-row").forEach((tr) => {
    const pick = () => {
      state.selectedTicker = tr.dataset.ticker;
      renderBanksTable(state.dashboard);
      loadTickerDetail(state.selectedTicker);
    };
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        pick();
      }
    });
  });
}

function pitPill(status, label) {
  const s = String(status || "");
  const isVerified = s.startsWith("CONFIRMED_") || s.startsWith("VERIFIED_");
  const cls = isVerified ? "pit-pill pit-verified" : "pit-pill pit-statutory";
  return `<span class="${cls}">${esc(label || s || "PIT")}</span>`;
}

function eventTypePill(evType, label) {
  const cls = evType === "cash_dividend"
    ? "ev-pill ev-cash"
    : (evType === "stock_dividend" ? "ev-pill ev-stock" : (evType === "issuance" ? "ev-pill ev-issuance" : "ev-pill"));
  return `<span class="${cls}">${esc(label || evType)}</span>`;
}

function fmtBil(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
  return Math.round(Number(v)).toLocaleString("en-US");
}

function renderBctcAndPlaybook(d) {
  const banks = d.banks || [];
  els.bctcBody.innerHTML = banks.map((b) => {
    const f = b.fundamental || {};
    return `
      <tr>
        <td><strong>${esc(b.ticker)}</strong></td>
        <td>${esc(f.fiscal_period || "N/A")}</td>
        <td>${esc(f.announce_date || "N/A")}</td>
        <td>${pitPill(f.pit_status || b.fund_pit_status, f.pit_status_vi)}</td>
        <td class="num">${fmtPct(f.roe_ttm, 1)}</td>
        <td class="num">${fmtPct(f.roa_ttm, 2)}</td>
        <td class="num">${fmtPct(f.nim_ttm, 2)}</td>
        <td class="num">${fmtPct(f.cir_proxy, 1)}</td>
        <td class="num">${fmtPct(f.ldr_proxy, 1)}</td>
        <td class="num ${(f.profit_growth_yoy || 0) >= 0 ? "pos" : "neg"}">${fmtPct(f.profit_growth_yoy, 1, true)}</td>
        <td class="num">${fmtPct(f.credit_growth_yoy, 1, true)}</td>
      </tr>
    `;
  }).join("");

  const rules = d.playbook_rules || [];
  els.playbookList.innerHTML = rules.length
    ? rules.map((r, i) => `<li><strong>R${i + 1}:</strong> ${esc(r)}</li>`).join("")
    : "<li>Chưa có quy tắc tự học nào được kích hoạt.</li>";
}

async function loadBctcHistory() {
  const tk = els.bctcHistoryTicker?.value || "VCB";
  try {
    const detail = await fetchJson(`/api/ticker/${encodeURIComponent(tk)}?days=30`);
    const quarters = detail.quarters || [];
    if (els.bctcHistoryHint) {
      els.bctcHistoryHint.textContent = `${tk}: ${quarters.length} quý khả dụng PIT (từ ${quarters[quarters.length - 1]?.fiscal_period || "—"} đến ${quarters[0]?.fiscal_period || "—"})`;
    }
    els.bctcHistoryBody.innerHTML = quarters.length
      ? quarters.map((q) => `
          <tr>
            <td><strong>${esc(q.fiscal_period)}</strong></td>
            <td>${pitPill(q.pit_status, q.pit_status_vi)}</td>
            <td class="num">${fmtBil(q.total_assets_bil)}</td>
            <td class="num">${fmtBil(q.profit_after_tax_bil)}</td>
            <td class="num">${fmtPct(q.roe_ttm, 1)}</td>
            <td class="num">${fmtPct(q.roa_ttm, 2)}</td>
            <td class="num">${fmtPct(q.nim_ttm, 2)}</td>
            <td class="num ${(q.profit_growth_yoy || 0) >= 0 ? "pos" : "neg"}">${fmtPct(q.profit_growth_yoy, 1, true)}</td>
            <td class="num">${fmtPct(q.credit_growth_yoy, 1, true)}</td>
          </tr>
        `).join("")
      : `<tr><td colspan="9" class="empty-cell">Chưa có lịch sử BCTC cho ${esc(tk)}.</td></tr>`;
  } catch (err) {
    els.bctcHistoryBody.innerHTML = `<tr><td colspan="9" class="empty-cell">Lỗi tải lịch sử BCTC: ${esc(err.message)}</td></tr>`;
  }
}

async function loadCorporateEvents() {
  const tk = els.eventsTickerFilter?.value || "ALL";
  try {
    const data = await fetchJson(`/api/events?ticker=${encodeURIComponent(tk)}&limit=30`);
    const items = data.items || [];
    if (els.eventsTotalHint) {
      els.eventsTotalHint.textContent = `Hiển thị ${items.length}/${data.total ?? items.length} sự kiện cổ tức & tăng vốn từ CafeF`;
    }
    els.eventsBody.innerHTML = items.length
      ? items.map((ev) => `
          <tr>
            <td>${esc(ev.ex_date)}</td>
            <td><strong>${esc(ev.ticker)}</strong></td>
            <td>${eventTypePill(ev.event_type, ev.event_type_vi)}</td>
            <td class="num">${esc(ev.value_text || (ev.value !== null ? `${ev.value}%` : "—"))}</td>
            <td class="wrap-cell">${esc(ev.raw_text)}</td>
          </tr>
        `).join("")
      : `<tr><td colspan="5" class="empty-cell">Chưa có dữ liệu sự kiện cho mã đã chọn.</td></tr>`;
  } catch (err) {
    els.eventsBody.innerHTML = `<tr><td colspan="5" class="empty-cell">Lỗi tải sự kiện: ${esc(err.message)}</td></tr>`;
  }
}

function renderPriceSvg(series) {
  const svg = els.priceChart;
  state.chartSeries = series || [];
  els.chartTooltip.classList.add("hidden");

  if (!series || series.length < 2) {
    svg.innerHTML = `<text x="320" y="120" fill="#9aa9be" font-size="13" text-anchor="middle">Chưa đủ dữ liệu biểu đồ</text>`;
    return;
  }
  const W = 640, H = 240, padL = 56, padR = 14, padT = 16, padB = 28;
  const vals = series.flatMap((p) => [p.close, p.sma20, p.sma50]).filter((x) => Number.isFinite(x));
  const minV = Math.min(...vals) * 0.99;
  const maxV = Math.max(...vals) * 1.01 || 1;
  const span = Math.max(1, maxV - minV);
  const xPos = (i) => padL + (i / (series.length - 1)) * (W - padL - padR);
  const yPos = (v) => padT + (1 - (v - minV) / span) * (H - padT - padB);
  const poly = (key) => series.map((p, i) => `${xPos(i).toFixed(1)},${yPos(p[key]).toFixed(1)}`).join(" ");
  const closePts = poly("close");
  const areaPts = `${xPos(0).toFixed(1)},${(H - padB).toFixed(1)} ${closePts} ${xPos(series.length - 1).toFixed(1)},${(H - padB).toFixed(1)}`;

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const v = minV + (1 - t) * span;
    const y = padT + t * (H - padT - padB);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#243247" stroke-dasharray="3,3" />
      <text x="${padL - 6}" y="${(y + 4).toFixed(1)}" fill="#9aa9be" font-size="10" text-anchor="end">${Math.round(v).toLocaleString("en-US")}</text>
    `;
  }).join("");

  const firstD = series[0].date;
  const midD = series[Math.floor(series.length / 2)].date;
  const lastD = series[series.length - 1].date;

  svg.innerHTML = `
    <defs>
      <linearGradient id="closeAreaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.24"/>
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0"/>
      </linearGradient>
    </defs>
    ${gridLines}
    <polygon points="${areaPts}" fill="url(#closeAreaGrad)" />
    <polyline fill="none" stroke="#f59e0b" stroke-width="1.5" points="${poly("sma50")}" />
    <polyline fill="none" stroke="#10b981" stroke-width="1.6" points="${poly("sma20")}" />
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${closePts}" />
    <line id="chartHoverLine" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#9aa9be" stroke-width="1" stroke-dasharray="3,3" opacity="0"/>
    <circle id="chartHoverDot" cx="0" cy="0" r="4.5" fill="#38bdf8" stroke="#ffffff" stroke-width="1.5" opacity="0"/>
    <text x="${padL}" y="${H - 7}" fill="#9aa9be" font-size="10">${firstD}</text>
    <text x="${((padL + W - padR) / 2).toFixed(1)}" y="${H - 7}" fill="#9aa9be" font-size="10" text-anchor="middle">${midD}</text>
    <text x="${W - padR}" y="${H - 7}" fill="#9aa9be" font-size="10" text-anchor="end">${lastD}</text>
  `;

  const updateHover = (clientX) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const svgX = ((clientX - rect.left) / rect.width) * W;
    const ratio = Math.max(0, Math.min(1, (svgX - padL) / (W - padL - padR)));
    const idx = Math.round(ratio * (series.length - 1));
    const pt = series[idx];
    if (!pt) return;

    const px = xPos(idx);
    const py = yPos(pt.close);
    const line = svg.querySelector("#chartHoverLine");
    const dot = svg.querySelector("#chartHoverDot");
    if (line && dot) {
      line.setAttribute("x1", px.toFixed(1));
      line.setAttribute("x2", px.toFixed(1));
      line.setAttribute("opacity", "0.85");
      dot.setAttribute("cx", px.toFixed(1));
      dot.setAttribute("cy", py.toFixed(1));
      dot.setAttribute("opacity", "1");
    }

    els.chartTooltip.innerHTML = `
      <strong>${esc(pt.date)}</strong> · Đóng: <strong>${fmtVnd(pt.close)}</strong><br/>
      SMA20: ${Math.round(pt.sma20).toLocaleString("en-US")} · SMA50: ${Math.round(pt.sma50).toLocaleString("en-US")} · KL: ${Number(pt.volume || 0).toLocaleString("en-US")}
    `;
    els.chartTooltip.classList.remove("hidden");
  };

  svg.onmousemove = (ev) => updateHover(ev.clientX);
  svg.onmouseleave = () => {
    const line = svg.querySelector("#chartHoverLine");
    const dot = svg.querySelector("#chartHoverDot");
    if (line) line.setAttribute("opacity", "0");
    if (dot) dot.setAttribute("opacity", "0");
    els.chartTooltip.classList.add("hidden");
  };
}

function renderAgentDetails(bank, detail) {
  if (!bank) return;
  els.detailChartTitle.textContent = `${bank.ticker} — Biểu đồ Giá & SMA20/50 (${detail.days} phiên)`;
  els.detailPriceBadge.textContent = `${fmtVnd(bank.close_vnd)} · RSI14: ${bank.rsi_14 !== null ? Number(bank.rsi_14).toFixed(1) : "N/A"}`;
  els.detailAgentTitle.textContent = `Hội đồng Đa Tác Tử: ${bank.ticker}`;
  els.detailActionBadge.innerHTML = actionLabel(bank.action);
  els.detailRationale.textContent = bank.rationale || "Không có ghi chú.";

  const agents = [
    { name: "ML Logistic", score: bank.ml_logistic_prior },
    { name: "ML MLP", score: bank.ml_mlp_prior },
    { name: "Technical", score: bank.tech_score },
    { name: "Fundamental", score: bank.fund_score },
    { name: "News PIT", score: bank.news_score },
    { name: "Judge Tổng", score: bank.judge_score },
  ];

  els.agentBars.innerHTML = agents.map((a) => {
    const val = Number(a.score || 0);
    const halfPct = Math.min(50, Math.abs(val) * 50);
    const leftPct = val >= 0 ? 50 : (50 - halfPct);
    const color = val >= 0.05 ? "var(--accent-buy)" : (val <= -0.05 ? "var(--accent-sell)" : "var(--accent-hold)");
    return `
      <div class="agent-bar-row">
        <span>${esc(a.name)}</span>
        <div class="bar-track-center">
          <div class="bar-midline"></div>
          <div class="bar-fill-div" style="left:${leftPct.toFixed(1)}%;width:${Math.max(2, halfPct).toFixed(1)}%;background:${color};"></div>
        </div>
        <span class="num">${val >= 0 ? "+" : ""}${val.toFixed(3)}</span>
      </div>
    `;
  }).join("");

  const dv = bank.debate_veto;
  if (els.detailDebateVeto) {
    if (dv) {
      const bullPct = Math.round(Number(dv.bull_conviction || 0) * 100);
      const bearPct = Math.round(Number(dv.bear_conviction || 0) * 100);
      const vetoCls = dv.veto_severity === "HARD_VETO"
        ? "veto-hard"
        : (dv.veto_severity === "SOFT_HAIRCUT" ? "veto-haircut" : "veto-ok");
      const vetoTitle = dv.veto_severity === "HARD_VETO"
        ? "PHỦ QUYẾT RỦI RO (HARD VETO)"
        : (dv.veto_severity === "SOFT_HAIRCUT" ? "CẢNH BÁO GIẢM TỶ TRỌNG" : "KIỂM DUYỆT AN TOÀN (OK)");
      els.detailDebateVeto.innerHTML = `
        <h3>Tranh biện Bull vs Bear (${dv.n_rounds || 2} vòng) &amp; Kiểm duyệt Veto</h3>
        <div class="debate-cols">
          <div class="debate-card debate-bull">
            <div class="debate-card-head"><span class="pos">Phe Mua (Bull)</span><span>${bullPct}%</span></div>
            <p>${esc(dv.bull_thesis || "")}</p>
          </div>
          <div class="debate-card debate-bear">
            <div class="debate-card-head"><span class="neg">Phe Bán / Rủi ro (Bear)</span><span>${bearPct}%</span></div>
            <p>${esc(dv.bear_thesis || "")}</p>
          </div>
        </div>
        <div class="veto-banner ${vetoCls}">
          <strong>${vetoTitle}:</strong> ${esc(dv.veto_rationale || "")}
        </div>
      `;
    } else {
      els.detailDebateVeto.innerHTML = "";
    }
  }

  const tNews = detail.news || [];
  els.detailTickerNews.innerHTML = tNews.length
    ? tNews.slice(0, 4).map((n) => `
        <li>
          <a href="${esc(safeUrl(n.url))}" target="_blank" rel="noopener noreferrer">${esc(n.title)}</a>
          <span class="hint">(${esc(n.source_label || n.source)} · ${esc(n.pub_date)} · ${esc(n.sentiment_vi || n.sentiment)})</span>
        </li>
      `).join("")
    : `<li class="hint">Chưa có tin trọng yếu gần đây cho ${esc(bank.ticker)}.</li>`;
}

async function loadTickerDetail(ticker) {
  if (!ticker) return;
  const reqId = ++state.detailReqSeq;
  try {
    const detail = await fetchJson(`/api/ticker/${encodeURIComponent(ticker)}?days=${state.chartDays}`);
    if (reqId !== state.detailReqSeq) return;
    const bank = (state.dashboard?.banks || []).find((b) => b.ticker === ticker);
    renderPriceSvg(detail.series || []);
    renderAgentDetails(bank, detail);
  } catch (err) {
    if (reqId === state.detailReqSeq) {
      showToast(`Không tải được chi tiết ${ticker}: ${err.message}`, true);
    }
  }
}

async function loadNewsFeed() {
  const ticker = els.newsTickerFilter.value;
  const source = els.newsSourceFilter.value;
  const mat = els.newsMatFilter.value;
  const q = els.newsSearchInput.value.trim();
  const url = `/api/news?ticker=${encodeURIComponent(ticker)}&source=${encodeURIComponent(source)}&materiality=${encodeURIComponent(mat)}&q=${encodeURIComponent(q)}&limit=30`;
  try {
    const data = await fetchJson(url);
    const items = data.items || [];
    els.newsTotalHint.textContent = `Hiển thị ${items.length}/${data.total ?? items.length} tin đã lọc PIT & chống trùng lặp`;
    els.newsFeedList.innerHTML = items.length
      ? items.map((n) => `
          <article class="news-item">
            <div class="news-meta">
              <strong>${esc(n.ticker)}</strong>
              <span class="news-pill">${esc(n.source_label || n.source)}</span>
              <span>Đăng: ${esc(n.pub_date)}</span>
              <span>Hiệu lực PIT: ${esc(n.effective_date)}</span>
              <span>Loại: ${esc(n.event_type_vi || n.event_type)}</span>
              <span>Cảm xúc: ${esc(n.sentiment_vi || n.sentiment)} (${n.sentiment_score ?? 0})</span>
              <span>Trọng yếu: ${esc(n.materiality_vi || n.materiality)}</span>
            </div>
            <a class="news-title-link" href="${esc(safeUrl(n.url))}" target="_blank" rel="noopener noreferrer">${esc(n.title)}</a>
            ${n.summary_en ? `<p class="news-summary">${esc(n.summary_en)}</p>` : ""}
          </article>
        `).join("")
      : `<div class="empty-cell">Không tìm thấy tin tức phù hợp bộ lọc.</div>`;
  } catch (err) {
    els.newsFeedList.innerHTML = `<div class="empty-cell">Lỗi tải tin tức: ${esc(err.message)}</div>`;
  }
}

function syncPresetHighlights() {
  const capStr = String(Math.round(Number(els.capitalInput.value || 0)));
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.cap === capStr);
  });
  const riskVal = els.riskSelect.value;
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.risk === riskVal);
  });
}

async function loadDashboard() {
  syncPresetHighlights();
  const cap = Number(els.capitalInput.value || 500000000);
  const risk = els.riskSelect.value || "balanced";
  const p0 = els.p0GuardToggle?.checked ? 1 : 0;
  try {
    const data = await fetchJson(`/api/state?capital=${encodeURIComponent(cap)}&risk=${encodeURIComponent(risk)}&p0=${p0}`);
    state.dashboard = data;
    if (data.synced_at) state.lastSyncedAt = data.synced_at;
    renderKpis(data);
    renderAllocationBar(data);
    renderBanksTable(data);
    renderBctcAndPlaybook(data);
    await loadTickerDetail(state.selectedTicker);
  } catch (err) {
    showToast(`Lỗi tải dữ liệu hệ thống: ${err.message}`, true);
  }
}

function formatBotText(raw) {
  const lines = esc(raw).split(/\r?\n/);
  let html = "";
  let inList = false;
  for (const line of lines) {
    const formatted = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`(.+?)`/g, "<code>$1</code>");
    if (/^\s*[-+*]\s+/.test(formatted)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${formatted.replace(/^\s*[-+*]\s+/, "")}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (formatted.trim()) html += `<p>${formatted}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function appendChatMessage(role, meta, text, citations = []) {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "msg-user" : "msg-bot"}`;
  const citHtml = citations && citations.length
    ? `<div class="msg-citations"><strong>Nguồn dẫn:</strong> ${citations.map((c) => `<a href="${esc(safeUrl(c.url))}" target="_blank" rel="noopener noreferrer">[${esc(c.ticker)} ${esc(c.pub_date)}]</a>`).join(" · ")}</div>`
    : "";
  div.innerHTML = `
    <div class="msg-meta">${esc(meta)}</div>
    <div class="msg-body">${formatBotText(text)}</div>
    ${citHtml}
  `;
  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return div;
}

function openChat() {
  els.chatPopover.classList.remove("hidden");
  els.chatFab.setAttribute("aria-expanded", "true");
  els.chatInput.focus();
}

function closeChat() {
  els.chatPopover.classList.add("hidden");
  els.chatFab.setAttribute("aria-expanded", "false");
  els.chatFab.focus();
}

async function sendChat(questionText) {
  const msg = String(questionText || "").trim();
  if (!msg) return;
  if (els.chatPopover.classList.contains("hidden")) openChat();

  appendChatMessage("user", "Bạn", msg);
  els.chatInput.value = "";
  els.chatSendBtn.disabled = true;
  const loader = appendChatMessage("bot", "Chatbot · Đang phân tích...", "Đang tổng hợp dữ liệu OHLCV, BCTC PIT và tin tức đa nguồn...");

  try {
    const res = await fetchJson("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: msg,
        history: state.chatHistory.slice(-6),
        capital: Number(els.capitalInput.value || 500000000),
        risk: els.riskSelect.value || "balanced",
        p0_guard: Boolean(els.p0GuardToggle?.checked),
        use_llm: els.useLlmToggle.checked,
      }),
    });
    loader.remove();
    const tag = res.fallback_used
      ? `0-Token Fallback (${res.as_of})`
      : `${res.model} · ${res.tokens} tok (~${res.cost_vnd} VND) · ${res.as_of}`;
    appendChatMessage("bot", tag, res.reply, res.citations || []);
    state.chatHistory.push({ role: "user", content: msg }, { role: "assistant", content: res.reply });
  } catch (err) {
    loader.remove();
    appendChatMessage("bot", "Lỗi phản hồi", `Không xử lý được câu hỏi: ${err.message}`);
  } finally {
    els.chatSendBtn.disabled = false;
    els.chatInput.focus();
  }
}

function setupTabs() {
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const targetId = btn.getAttribute("aria-controls");
      document.getElementById(targetId)?.classList.remove("hidden");
      if (targetId === "panel-news") loadNewsFeed();
      if (targetId === "panel-bctc") {
        loadBctcHistory();
        loadCorporateEvents();
      }
    });
  });
}

async function pollBackgroundSync() {
  try {
    const h = await fetchJson("/api/health");
    updateAutoSyncPill(h.auto_sync, h.synced_at);
    if (h.synced_at && state.lastSyncedAt && h.synced_at !== state.lastSyncedAt) {
      state.lastSyncedAt = h.synced_at;
      await loadDashboard();
      await loadNewsFeed();
      showToast("Bot vừa tự động cập nhật dữ liệu đa nguồn mới nhất.");
    } else if (h.synced_at && !state.lastSyncedAt) {
      state.lastSyncedAt = h.synced_at;
    }
  } catch {
    // Ignore transient polling hiccups
  }
}

els.applyCfgBtn.addEventListener("click", loadDashboard);
els.riskSelect.addEventListener("change", loadDashboard);
els.p0GuardToggle?.addEventListener("change", loadDashboard);

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.capitalInput.value = btn.dataset.cap;
    loadDashboard();
  });
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.riskSelect.value = btn.dataset.risk;
    loadDashboard();
  });
});

document.querySelectorAll(".tf-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.chartDays = Number(btn.dataset.days || 90);
    document.querySelectorAll(".tf-btn").forEach((b) => b.classList.toggle("active", b === btn));
    loadTickerDetail(state.selectedTicker);
  });
});

els.syncBtn.addEventListener("click", async () => {
  els.syncBtn.disabled = true;
  els.syncBtn.classList.add("spinning");
  els.autoSyncPill.classList.add("syncing");
  els.autoSyncText.textContent = "Đang đồng bộ đa nguồn...";
  try {
    const res = await fetchJson("/api/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "online_hedge",
        max_new_news: 15,
        capital: Number(els.capitalInput.value || 500000000),
        risk: els.riskSelect.value || "balanced",
        p0_guard: Boolean(els.p0GuardToggle?.checked),
      }),
    });
    state.dashboard = res.state;
    if (res.state?.synced_at) state.lastSyncedAt = res.state.synced_at;
    renderKpis(res.state);
    renderAllocationBar(res.state);
    renderBanksTable(res.state);
    renderBctcAndPlaybook(res.state);
    await loadTickerDetail(state.selectedTicker);
    await loadNewsFeed();
    showToast(res.message || "Đã đồng bộ dữ liệu đa nguồn mới nhất.");
  } catch (err) {
    showToast(`Đồng bộ thất bại: ${err.message}`, true);
  } finally {
    els.syncBtn.disabled = false;
    els.syncBtn.classList.remove("spinning");
    els.autoSyncPill.classList.remove("syncing");
  }
});

els.newsTickerFilter.addEventListener("change", loadNewsFeed);
els.newsSourceFilter.addEventListener("change", loadNewsFeed);
els.newsMatFilter.addEventListener("change", loadNewsFeed);
els.bctcHistoryTicker?.addEventListener("change", loadBctcHistory);
els.eventsTickerFilter?.addEventListener("change", loadCorporateEvents);
els.newsSearchInput.addEventListener("input", () => {
  window.clearTimeout(state.newsTimer);
  state.newsTimer = window.setTimeout(loadNewsFeed, 250);
});

els.chatFab.addEventListener("click", () => {
  if (els.chatPopover.classList.contains("hidden")) openChat();
  else closeChat();
});
els.chatCloseBtn.addEventListener("click", closeChat);
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && !els.chatPopover.classList.contains("hidden")) {
    closeChat();
  }
});

els.chatForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  sendChat(els.chatInput.value);
});

els.chatInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    sendChat(els.chatInput.value);
  }
});

document.querySelectorAll(".chip-btn").forEach((chip) => {
  chip.addEventListener("click", () => sendChat(chip.dataset.prompt));
});

setupTabs();
loadDashboard();
loadNewsFeed();
loadDigestPanel();
loadWebPushConfig();
loadBctcHistory();
loadCorporateEvents();
window.setInterval(pollBackgroundSync, 20000);

async function loadDigestPanel() {
  if (!els.digestStacksGrid) return;
  const days = Number(els.digestDaysSelect?.value || 3);
  const mode = els.digestModeSelect?.value || "auto";
  const cap = Number(els.capitalInput?.value || 500000000);
  const risk = els.riskSelect?.value || "balanced";
  const p0 = els.p0GuardToggle?.checked ? 1 : 0;
  try {
    const d = await fetchJson(`/api/digest?days=${days}&mode=${encodeURIComponent(mode)}&capital=${encodeURIComponent(cap)}&risk=${encodeURIComponent(risk)}&p0=${p0}`);
    const modeTag = d.mode_used === "llm" ? `Gemini AI (${d.tokens_used || 0} tok)` : "0-Token";
    if (els.digestHeadlineHint) {
      els.digestHeadlineHint.textContent = `${d.executive_headline || ""} · [${modeTag}]`;
    }
    const stacks = d.stacks || [];
    els.digestStacksGrid.innerHTML = stacks.length
      ? stacks.map((st) => `
          <article class="digest-stack-card">
            <div class="digest-stack-head">
              <span><strong>${esc(st.ticker)}</strong> · Gom ${Number(st.n_notifications || 0)} tin</span>
              <span class="badge badge-${esc(st.action)}">${esc(st.priority)}</span>
            </div>
            <h3 class="digest-stack-title">${esc(st.apple_summary_title)}</h3>
            <p class="digest-stack-body">${esc(st.apple_summary_body)}</p>
            <div class="digest-stack-prop prop-${esc(st.action)}">💡 ${esc(st.proposal_line)}</div>
          </article>
        `).join("")
      : `<div class="empty-cell">Chưa có thông báo gom nhóm mới.</div>`;
  } catch (err) {
    els.digestStacksGrid.innerHTML = `<div class="empty-cell">Lỗi tải bản tóm tắt gom nhóm: ${esc(err.message)}</div>`;
  }
}

async function loadWebPushConfig() {
  if (!els.webPushStatus) return;
  try {
    const c = await fetchJson("/api/push/config");
    if (els.webNtfyTopic) els.webNtfyTopic.value = c.ntfy_topic || "";
    if (els.webAutoPushCheck) els.webAutoPushCheck.checked = Boolean(c.auto_push_on_sync);
    const parts = [];
    if (c.ntfy_configured) parts.push(`ntfy: ${c.ntfy_topic}`);
    if (c.telegram_configured) parts.push(`Telegram: ${c.telegram_chat_id_masked}`);
    els.webPushStatus.textContent = parts.length ? `Đã kết nối (${parts.join(" · ")})` : "Chưa cấu hình kênh đẩy ĐT";
  } catch {
    els.webPushStatus.textContent = "Không đọc được cấu hình đẩy ĐT";
  }
}

els.digestDaysSelect?.addEventListener("change", loadDigestPanel);
els.digestModeSelect?.addEventListener("change", loadDigestPanel);
els.digestRefreshBtn?.addEventListener("click", loadDigestPanel);
els.digestPushConfigBtn?.addEventListener("click", () => {
  const opening = els.digestPushDrawer?.classList.toggle("hidden") === false;
  if (opening) loadWebPushConfig();
});
els.webPreviewPushBtn?.addEventListener("click", async () => {
  if (!els.webPushPreviewBox) return;
  els.webPushPreviewBox.classList.remove("hidden");
  els.webPushPreviewBox.textContent = "Đang dựng bản xem trước tin nhắn điện thoại...";
  try {
    const days = Number(els.digestDaysSelect?.value || 3);
    const mode = els.digestModeSelect?.value || "auto";
    const cap = Number(els.capitalInput?.value || 500000000);
    const risk = els.riskSelect?.value || "balanced";
    const p0 = els.p0GuardToggle?.checked ? 1 : 0;
    const pv = await fetchJson(`/api/push/preview?days=${days}&mode=${encodeURIComponent(mode)}&capital=${encodeURIComponent(cap)}&risk=${encodeURIComponent(risk)}&p0=${p0}`);
    const linksHtml = (pv.top_links || [])
      .map((l) => `<div>🔗 <a href="${esc(safeUrl(l.url))}" target="_blank" rel="noopener noreferrer">${esc(l.ticker)}: ${esc(l.title)} (${esc(l.source_label)})</a></div>`)
      .join("");
    els.webPushPreviewBox.innerHTML = `<strong>${esc(pv.title || "")}</strong>\n${esc(pv.body || "")}${linksHtml ? `\n\n${linksHtml}` : ""}`;
  } catch (err) {
    els.webPushPreviewBox.textContent = `Lỗi tải xem trước: ${err.message}`;
  }
});
els.webSavePushBtn?.addEventListener("click", async () => {
  try {
    const payload = {
      ntfy_topic: els.webNtfyTopic?.value.trim() || "",
      auto_push_on_sync: Boolean(els.webAutoPushCheck?.checked),
    };
    const tok = els.webTgToken?.value.trim();
    const cid = els.webTgChatId?.value.trim();
    if (tok) payload.telegram_bot_token = tok;
    if (cid) payload.telegram_chat_id = cid;
    await fetchJson("/api/push/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (els.webTgToken) els.webTgToken.value = "";
    await loadWebPushConfig();
    showToast("Đã lưu cấu hình gửi thông báo về điện thoại.");
  } catch (err) {
    showToast(`Lưu cấu hình thất bại: ${err.message}`, true);
  }
});
els.digestSendMobileBtn?.addEventListener("click", async () => {
  els.digestSendMobileBtn.disabled = true;
  try {
    const res = await fetchJson("/api/push/send", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        days: Number(els.digestDaysSelect?.value || 3),
        mode: els.digestModeSelect?.value || "auto",
        force: true,
        capital: Number(els.capitalInput?.value || 500000000),
        risk: els.riskSelect?.value || "balanced",
        p0_guard: Boolean(els.p0GuardToggle?.checked),
      }),
    });
    showToast(res.message || "Đã gửi tóm tắt về điện thoại!");
  } catch (err) {
    showToast(err.message || "Chưa cấu hình kênh đẩy ĐT.", true);
    els.digestPushDrawer?.classList.remove("hidden");
  } finally {
    els.digestSendMobileBtn.disabled = false;
  }
});
