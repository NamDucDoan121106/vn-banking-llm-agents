const state = {
  dashboard: null,
  selectedTicker: null,
  actionFilter: "ALL",
  sortKey: "rank",
  sortDir: "asc",
  chartMode: "candle",
  chartDays: 90,
  chartSeries: [],
  detailReqSeq: 0,
  chatHistory: [],
  newsTimer: null,
  lastSyncedAt: null,
};

const BANK_COLORS = [
  "var(--series-1)",
  "var(--series-2)",
  "var(--series-3)",
  "var(--series-4)",
  "var(--series-5)",
  "var(--series-6)",
  "var(--series-7)",
];

const BANK_FULL_NAMES = {
  VCB: "Vietcombank",
  BID: "BIDV",
  CTG: "VietinBank",
  MBB: "MB Bank",
  ACB: "ACB",
  TCB: "Techcombank",
  VPB: "VPBank",
};

const PAGE_TITLES = {
  "tab-recommend": "Đề xuất Đầu tư",
  "tab-digest": "Bản tin Gom nhóm & ĐT",
  "tab-news": "Tin tức Đa nguồn",
  "tab-bctc": "BCTC & Sự kiện (2020–2026)",
};

const REGIME_VI = {
  BULL_CALM: "Thị trường đang tăng ổn định",
  BULL_VOLATILE: "Thị trường đang tăng nhưng biến động mạnh",
  SIDEWAYS: "Thị trường đang đi ngang tích lũy",
  BEAR_STRESS: "Thị trường đang giảm và biến động mạnh",
};

const ACTION_VI = {
  BUY: "Mua thêm",
  HOLD: "Nắm giữ",
  REDUCE: "Giảm tỷ trọng",
};

const ACTION_ICONS = {
  BUY: `<svg width="11" height="11" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M6 10V2M2.5 5.5L6 2l3.5 3.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  HOLD: `<svg width="11" height="11" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M2 6h8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>`,
  REDUCE: `<svg width="11" height="11" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M6 2v8M2.5 6.5L6 10l3.5-3.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
};

const VETO_VI = {
  HARD_VETO: "Cảnh báo rủi ro: Tạm dừng mua mới",
  SOFT_HAIRCUT: "Kiểm soát rủi ro: Nên hạ bớt tỷ trọng",
  NONE: "Kiểm duyệt rủi ro: An toàn",
};

const THEME_STORAGE_KEY = "hose_ai_theme";
const LLM_CFG_STORAGE_KEY = "hose_ai_llm_cfg";

const els = {
  sidebarDrawer: document.getElementById("sidebarDrawer"),
  sidebarScrim: document.getElementById("sidebarScrim"),
  sidebarOpenBtn: document.getElementById("sidebarOpenBtn"),
  sidebarCloseBtn: document.getElementById("sidebarCloseBtn"),
  workspacePageTitle: document.getElementById("workspacePageTitle"),
  topbarRegimePill: document.getElementById("topbarRegimePill"),
  tickerQuickRail: document.getElementById("tickerQuickRail"),
  capitalInput: document.getElementById("capitalInput"),
  capitalPretty: document.getElementById("capitalPretty"),
  riskSelect: document.getElementById("riskSelect"),
  p0GuardToggle: document.getElementById("p0GuardToggle"),
  applyCfgBtn: document.getElementById("applyCfgBtn"),
  aiProviderSelect: document.getElementById("aiProviderSelect"),
  aiModelInput: document.getElementById("aiModelInput"),
  ollamaUrlInput: document.getElementById("ollamaUrlInput"),
  colabZipInput: document.getElementById("colabZipInput"),
  colabImportBtn: document.getElementById("colabImportBtn"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeToggleLabel: document.getElementById("themeToggleLabel"),
  themeIconMoon: document.getElementById("themeIconMoon"),
  themeIconSun: document.getElementById("themeIconSun"),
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
  kpiInvested: document.getElementById("kpiInvested"),
  allocMiniBar: document.getElementById("allocMiniBar"),
  kpiCashReserve: document.getElementById("kpiCashReserve"),
  kpiTopPick: document.getElementById("kpiTopPick"),
  kpiTopPickSub: document.getElementById("kpiTopPickSub"),
  jumpTopPickBtn: document.getElementById("jumpTopPickBtn"),
  sourcesSummaryChips: document.getElementById("sourcesSummaryChips"),
  allocCapHint: document.getElementById("allocCapHint"),
  allocVisualBar: document.getElementById("allocVisualBar"),
  allocLegend: document.getElementById("allocLegend"),
  banksBody: document.getElementById("banksBody"),
  detailSection: document.getElementById("detailSection"),
  detailChartTitle: document.getElementById("detailChartTitle"),
  detailPriceBadge: document.getElementById("detailPriceBadge"),
  chartModeCandle: document.getElementById("chartModeCandle"),
  chartModeLine: document.getElementById("chartModeLine"),
  chartLegend: document.getElementById("chartLegend"),
  priceChart: document.getElementById("priceChart"),
  chartTooltip: document.getElementById("chartTooltip"),
  detailPriceStrip: document.getElementById("detailPriceStrip"),
  detailAgentTitle: document.getElementById("detailAgentTitle"),
  detailActionBadge: document.getElementById("detailActionBadge"),
  detailConvictionPill: document.getElementById("detailConvictionPill"),
  detailProbBar: document.getElementById("detailProbBar"),
  modelEvalAsOf: document.getElementById("modelEvalAsOf"),
  rollingEvalStrip: document.getElementById("rollingEvalStrip"),
  oosEvalTableBody: document.getElementById("oosEvalTableBody"),
  askBankAiBtn: document.getElementById("askBankAiBtn"),
  detailProposalBox: document.getElementById("detailProposalBox"),
  agentBars: document.getElementById("agentBars"),
  detailDebateVeto: document.getElementById("detailDebateVeto"),
  detailTickerNews: document.getElementById("detailTickerNews"),
  digestTabCount: document.getElementById("digestTabCount"),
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

function cssVar(name, fallback = "") {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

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

function fmtCapitalPretty(val) {
  const num = Number(val || 0);
  if (!Number.isFinite(num) || num <= 0) return "";
  if (num >= 1_000_000_000) {
    const ty = num / 1_000_000_000;
    return `${Number.isInteger(ty) ? ty : ty.toFixed(2).replace(/\.?0+$/, "")} tỷ VND`;
  }
  const tr = num / 1_000_000;
  return `${Number.isInteger(tr) ? tr : tr.toFixed(1)} triệu VND`;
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
  els.statusToast.style.borderColor = isError ? "var(--bear-solid)" : "var(--accent-info)";
  els.statusToast.classList.remove("hidden");
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => els.statusToast.classList.add("hidden"), 6000);
}

function actionBadge(act) {
  const key = act === "BUY" || act === "REDUCE" ? act : "HOLD";
  return `<span class="badge badge-${key}">${ACTION_ICONS[key]}<span>${esc(ACTION_VI[key])}</span></span>`;
}

function vetoChip(dv) {
  if (!dv || !dv.veto_triggered) return "";
  if (dv.veto_severity === "HARD_VETO") {
    return `<span class="veto-chip veto-chip-hard" title="Bị bộ lọc rủi ro chặn mở vị thế Mua mới">Chặn Mua (Veto)</span>`;
  }
  if (dv.veto_severity === "SOFT_HAIRCUT") {
    const mult = Number(dv.exposure_multiplier ?? 1);
    return `<span class="veto-chip veto-chip-soft" title="Hệ số tỷ trọng sau kiểm soát rủi ro: ${mult.toFixed(2)}x">Hạ tỷ trọng (${mult.toFixed(2)}x)</span>`;
  }
  return "";
}

function convictionPill(tier, label) {
  const key = tier === "HIGH" || tier === "CAUTIOUS" ? tier : "MEDIUM";
  const text = label || (key === "HIGH" ? "Độ tin cậy cao" : (key === "CAUTIOUS" ? "Thận trọng" : "Trung bình"));
  return `<span class="conv-pill conv-pill-${key}">${esc(text)}</span>`;
}

function renderModelEval(modelEval) {
  if (!els.rollingEvalStrip || !els.oosEvalTableBody) return;
  const ev = modelEval || {};
  const roll = ev.rolling_live || {};
  const bench = Array.isArray(ev.oos_benchmark) ? ev.oos_benchmark : [];

  if (els.modelEvalAsOf) {
    els.modelEvalAsOf.textContent = ev.as_of ? `Cập nhật: ${ev.as_of}` : "Chưa có";
  }

  const fmtRatioPct = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
  const fmtIc = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(4)}`);

  const kpis = [
    { label: `Trượt ${roll.lookback_sessions || 90} phiên (Accuracy 3 lớp)`, val: fmtRatioPct(roll.accuracy_3class), sub: `${roll.n_samples || 0} mẫu (${roll.date_from || "—"} → ${roll.date_to || "—"})` },
    { label: "Macro-F1 trượt", val: roll.macro_f1 !== null && roll.macro_f1 !== undefined ? Number(roll.macro_f1).toFixed(3) : "—", sub: "Cân bằng 3 lớp Tăng/Ngang/Giảm" },
    { label: "Tỷ lệ trúng Mua / Bán", val: `${fmtRatioPct(roll.buy_hit_rate)} / ${fmtRatioPct(roll.sell_hit_rate)}`, sub: `HC Mua: ${fmtRatioPct(roll.hc_buy_hit_rate)} (${roll.hc_signals || 0} tín hiệu)` },
    { label: "RankIC trượt (Xếp hạng chéo)", val: fmtIc(roll.mean_rank_ic), sub: "Spearman (cao hơn = chọn mã tốt hơn)" },
  ];
  els.rollingEvalStrip.innerHTML = kpis.map((k) => `
    <div class="eval-kpi">
      <span>${esc(k.label)}</span>
      <strong>${esc(k.val)}</strong>
      <small>${esc(k.sub)}</small>
    </div>
  `).join("");

  if (!bench.length) {
    els.oosEvalTableBody.innerHTML = `<tr><td colspan="9" class="empty-cell">Chưa có bảng kiểm định Out-of-Sample.</td></tr>`;
    return;
  }

  const modelLabels = {
    ML_Logistic: "ML_Logistic (cũ)",
    ML_MLP: "ML_MLP (cũ)",
    ML_Ensemble3C_AllFeat: "Ensemble 3C (mới)",
    M5_PostFix_Rule: "M5 Rule (cũ)",
    M7_DebateR2_Veto_PostFix: "M7 Debate+Veto (cũ)",
    M8_Ensemble3C_DebateR2_Veto: "M8 Ensemble3C+Debate (mới)",
  };
  els.oosEvalTableBody.innerHTML = bench.map((r) => {
    const isNew = r.model === "ML_Ensemble3C_AllFeat" || r.model === "M8_Ensemble3C_DebateR2_Veto";
    const icVal = r.mean_rank_ic;
    const icCls = icVal !== null && icVal !== undefined && Number(icVal) > 0 ? "pos" : (icVal !== null && icVal !== undefined && Number(icVal) < 0 ? "neg" : "neu");
    return `
      <tr class="${isNew ? "eval-row-new" : ""}">
        <td class="mono">${esc(r.window)}</td>
        <td><strong>${esc(modelLabels[r.model] || r.model)}</strong></td>
        <td class="num">${esc(r.n_samples)}</td>
        <td class="num"><strong>${fmtRatioPct(r.accuracy_3class)}</strong></td>
        <td class="num">${r.macro_f1 !== null && r.macro_f1 !== undefined ? Number(r.macro_f1).toFixed(3) : "—"}</td>
        <td class="num">${fmtRatioPct(r.buy_hit_rate)}</td>
        <td class="num">${fmtRatioPct(r.sell_hit_rate)}</td>
        <td class="num">${fmtRatioPct(r.hc_buy_hit_rate)}</td>
        <td class="num ${icCls}">${fmtIc(icVal)}</td>
      </tr>
    `;
  }).join("");
}

function getLlmConfig() {
  const provider = (els.aiProviderSelect?.value || "gemini").trim().toLowerCase();
  const model = (els.aiModelInput?.value || (provider === "ollama" ? "qwen2.5:14b" : "gemini-3.1-flash-lite")).trim();
  const ollamaUrl = (els.ollamaUrlInput?.value || "").trim();
  return { provider, model, ollama_url: ollamaUrl };
}

function saveLlmConfig() {
  try {
    window.localStorage.setItem(LLM_CFG_STORAGE_KEY, JSON.stringify(getLlmConfig()));
  } catch {
    // Ignore storage errors
  }
}

function hasSavedLlmConfig() {
  try {
    return Boolean(window.localStorage.getItem(LLM_CFG_STORAGE_KEY));
  } catch {
    return false;
  }
}

function applyLlmDefaults(defaults) {
  if (!defaults || hasSavedLlmConfig()) return;
  if (defaults.provider && els.aiProviderSelect) els.aiProviderSelect.value = defaults.provider;
  if (defaults.model && els.aiModelInput) els.aiModelInput.value = defaults.model;
  if (typeof defaults.ollama_url === "string" && els.ollamaUrlInput) els.ollamaUrlInput.value = defaults.ollama_url;
}

function initLlmConfig() {
  try {
    const raw = window.localStorage.getItem(LLM_CFG_STORAGE_KEY);
    if (!raw) return;
    const cfg = JSON.parse(raw);
    if (cfg.provider && els.aiProviderSelect) els.aiProviderSelect.value = cfg.provider;
    if (cfg.model && els.aiModelInput) els.aiModelInput.value = cfg.model;
    if (typeof cfg.ollama_url === "string" && els.ollamaUrlInput) els.ollamaUrlInput.value = cfg.ollama_url;
  } catch {
    // Ignore malformed saved state
  }
}

function bankFullName(ticker) {
  return BANK_FULL_NAMES[String(ticker || "").toUpperCase()] || "";
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || data.message || `HTTP ${res.status}`);
  return data;
}

/* Sidebar Drawer (Tablet / Mobile) */
function openSidebar() {
  els.sidebarDrawer?.classList.add("open");
  els.sidebarScrim?.classList.remove("hidden");
  els.sidebarOpenBtn?.setAttribute("aria-expanded", "true");
  els.sidebarCloseBtn?.focus();
}

function closeSidebar() {
  els.sidebarDrawer?.classList.remove("open");
  els.sidebarScrim?.classList.add("hidden");
  els.sidebarOpenBtn?.setAttribute("aria-expanded", "false");
}

/* Theme Handling (OLED Dark default + Light AA) */
function applyTheme(theme) {
  const isLight = theme === "light";
  if (isLight) {
    document.documentElement.setAttribute("data-theme", "light");
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
  els.themeIconMoon?.classList.toggle("hidden", isLight);
  els.themeIconSun?.classList.toggle("hidden", !isLight);
  if (els.themeToggleLabel) {
    els.themeToggleLabel.textContent = isLight ? "Giao diện tối" : "Giao diện sáng";
  }
  if (state.chartSeries.length >= 2) {
    renderPriceSvg(state.chartSeries);
  }
}

function initTheme() {
  let saved = "dark";
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === "light" || stored === "dark") saved = stored;
  } catch {
    // Ignore storage errors
  }
  applyTheme(saved);
}

function toggleTheme() {
  const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // Ignore storage errors
  }
  applyTheme(next);
}

function updateAutoSyncPill(autoSync, fallbackSyncedAt = "") {
  const syncInfo = autoSync || {};
  const isRunning = Boolean(syncInfo.running);
  els.autoSyncPill.classList.toggle("syncing", isRunning);
  els.syncBtn.classList.toggle("spinning", isRunning);
  els.syncBtn.disabled = isRunning;

  if (isRunning) {
    els.autoSyncText.textContent = "Đang cập nhật dữ liệu...";
    els.syncMeta.textContent = "CafeF · Vietstock · VnExpress";
    return;
  }

  const lastAt = syncInfo.last_sync_at || fallbackSyncedAt;
  const nextAt = syncInfo.next_sync_at;
  const intervalMin = syncInfo.interval_minutes || 30;
  els.autoSyncText.textContent = syncInfo.enabled
    ? `Tự động cập nhật (${intervalMin}p)`
    : "Tự động cập nhật";
  const lastShort = lastAt ? lastAt.slice(5, 16).replace("T", " ") : "Chưa có";
  const nextTxt = nextAt ? ` · ${fmtShortTime(nextAt)}` : "";
  els.syncMeta.textContent = `${lastShort}${nextTxt}`;

  const sources = syncInfo.sources || [];
  if (sources.length && els.sourcesSummaryChips) {
    els.sourcesSummaryChips.innerHTML = sources
      .map((src) => `<span class="src-tag">${esc(src)}</span>`)
      .join("");
  }
}

function renderTickerQuickRail(d) {
  if (!els.tickerQuickRail) return;
  const banks = d?.banks || [];
  if (!banks.length) {
    els.tickerQuickRail.innerHTML = "";
    return;
  }
  els.tickerQuickRail.innerHTML = banks.map((b) => {
    const r = Number(b.ret_1d || 0);
    const cls = r > 0 ? "pos" : (r < 0 ? "neg" : "neu");
    const active = b.ticker === state.selectedTicker ? " active" : "";
    return `
      <button type="button" class="rail-pill${active}" data-rail-ticker="${esc(b.ticker)}" aria-label="Xem nhanh ${esc(b.ticker)}">
        <strong>${esc(b.ticker)}</strong>
        <span class="${cls}">${fmtPct(b.ret_1d, 1, true)}</span>
      </button>
    `;
  }).join("");

  els.tickerQuickRail.querySelectorAll(".rail-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tk = btn.dataset.railTicker;
      if (!tk) return;
      state.selectedTicker = tk;
      const recTab = document.getElementById("tab-recommend");
      if (recTab) activateTab(recTab, false);
      renderTickerQuickRail(state.dashboard);
      renderBanksTable(state.dashboard);
      loadTickerDetail(tk);
      els.detailSection?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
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

  const friendlyReg = reg.friendly_vi || REGIME_VI[reg.name] || reg.name || "Chưa xác định";
  const vniTxt = reg.vni_close ? `VN-Index ${Number(reg.vni_close).toLocaleString("en-US")}` : "VN-Index N/A";
  const capPct = reg.adjusted_max_exposure_pct ?? 0;

  if (els.topbarRegimePill) {
    els.topbarRegimePill.textContent = `${vniTxt} · Tối đa ${capPct}% CP`;
  }
  els.kpiRegime.textContent = friendlyReg;
  els.kpiVniStats.textContent = `${vniTxt} · Tỷ trọng cổ phiếu tối đa nên giữ: ${capPct}%`;

  const invPct = Number(alloc.invested_pct ?? 0);
  els.kpiInvested.textContent = `${invPct.toFixed(1)}% (${fmtVnd(alloc.invested_vnd)})`;
  els.allocMiniBar.style.width = `${Math.max(0, Math.min(100, invPct))}%`;
  els.kpiCashReserve.textContent = `Tiền mặt giữ lại: ${alloc.cash_pct ?? 0}% (${fmtVnd(alloc.cash_reserve_vnd)})`;

  if (banks.length) {
    const top1 = banks[0];
    const tName = bankFullName(top1.ticker);
    els.kpiTopPick.innerHTML = `<span class="mono">${esc(top1.ticker)}</span>${tName ? ` <span class="hint">(${esc(tName)})</span>` : ""} ${actionBadge(top1.action)}`;
    els.kpiTopPickSub.textContent = top1.target_shares > 0
      ? `Đề xuất ${Number(top1.target_shares).toLocaleString("en-US")} cp (${top1.actual_weight_pct}% vốn) · Điểm ${Number(top1.judge_score).toFixed(3)}`
      : `Giá ${fmtVnd(top1.close_vnd)} · Điểm tổng hợp ${Number(top1.judge_score).toFixed(3)}`;
  } else {
    els.kpiTopPick.textContent = "—";
    els.kpiTopPickSub.textContent = "Chưa có dữ liệu";
  }

  els.kpiDate.textContent = d.as_of || "N/A";
  els.kpiSource.textContent = d.data_source_mode === "live"
    ? "Nguồn: Dữ liệu trực tuyến đa nguồn"
    : "Nguồn: Bộ dữ liệu nghiên cứu BM02";
  const bctcTxt = `${fund.eligible_rows ?? 0}/${fund.total_rows ?? 56} kỳ BCTC`;
  els.kpiCorpus.textContent = `${(ohlcv.total_rows || 0).toLocaleString("en-US")} phiên · ${(news.total_live_news_rows || 0).toLocaleString("en-US")} tin · ${bctcTxt}`;

  if (d.disclaimer) els.disclaimerFooter.textContent = d.disclaimer;
}

function renderAllocationBar(d) {
  const banks = d.banks || [];
  const alloc = d.allocation_summary || {};
  const reg = d.regime || {};
  const picks = banks.filter((b) => Number(b.actual_weight_pct) > 0);
  const cashPct = Math.max(0, Number(alloc.cash_pct ?? 100));

  els.allocCapHint.textContent = `Tỷ trọng cổ phiếu tối đa: ${reg.adjusted_max_exposure_pct ?? 0}% · Đề xuất ${picks.length}/${alloc.top_k ?? 3} mã`;

  const segs = picks.map((b, i) => ({
    label: `${b.ticker} (${Number(b.actual_weight_pct).toFixed(1)}%)`,
    pct: Number(b.actual_weight_pct),
    color: BANK_COLORS[i % BANK_COLORS.length],
  }));
  segs.push({
    label: `Tiền mặt (${cashPct.toFixed(1)}%)`,
    pct: cashPct,
    color: "var(--cash-swatch)",
  });

  els.allocVisualBar.innerHTML = segs
    .map((s) => `<div class="alloc-seg" style="width:${s.pct.toFixed(2)}%;background:${s.color}" title="${esc(s.label)}"></div>`)
    .join("");

  els.allocLegend.innerHTML = segs
    .map((s) => `<span class="alloc-leg-item"><i class="alloc-swatch" style="background:${s.color}"></i>${esc(s.label)}</span>`)
    .join("");
}

function updateSortIndicators() {
  document.querySelectorAll("th.sortable").forEach((th) => {
    const ind = th.querySelector(".sort-ind");
    if (th.dataset.sort === state.sortKey) {
      th.setAttribute("aria-sort", state.sortDir === "asc" ? "ascending" : "descending");
      if (ind) ind.textContent = state.sortDir === "asc" ? "▲" : "▼";
    } else {
      th.setAttribute("aria-sort", "none");
      if (ind) ind.textContent = "";
    }
  });
}

function renderBanksTable(d) {
  const allBanks = d?.banks || [];
  if (!allBanks.length) {
    els.banksBody.innerHTML = `<tr><td colspan="11" class="empty-cell">Không có dữ liệu cổ phiếu.</td></tr>`;
    return;
  }
  if (!state.selectedTicker || !allBanks.some((b) => b.ticker === state.selectedTicker)) {
    state.selectedTicker = allBanks[0].ticker;
  }

  let rows = state.actionFilter === "ALL"
    ? [...allBanks]
    : allBanks.filter((b) => b.action === state.actionFilter);

  rows.sort((a, b) => {
    const av = a[state.sortKey];
    const bv = b[state.sortKey];
    const na = av === null || av === undefined ? -Infinity : Number(av);
    const nb = bv === null || bv === undefined ? -Infinity : Number(bv);
    return state.sortDir === "asc" ? na - nb : nb - na;
  });

  updateSortIndicators();

  if (!rows.length) {
    els.banksBody.innerHTML = `<tr><td colspan="11" class="empty-cell">Không có cổ phiếu nào khớp bộ lọc tín hiệu này.</td></tr>`;
    return;
  }

  els.banksBody.innerHTML = rows.map((b) => {
    const r1Cls = (b.ret_1d || 0) >= 0 ? "pos" : "neg";
    const m5Cls = (b.momentum_5d || 0) >= 0 ? "pos" : "neg";
    const jCls = b.judge_score >= 0.06 ? "pos" : (b.judge_score <= -0.10 ? "neg" : "neu");
    const selCls = b.ticker === state.selectedTicker ? " selected" : "";
    const wPct = Number(b.actual_weight_pct || 0);
    const barW = Math.min(100, wPct * 2);
    const fullName = bankFullName(b.ticker);
    return `
      <tr class="bank-row${selCls}" data-ticker="${esc(b.ticker)}" tabindex="0" role="button" aria-label="Xem chi tiết ${esc(b.ticker)}">
        <td class="mono">${b.rank}</td>
        <td><strong class="mono">${esc(b.ticker)}</strong>${fullName ? `<span class="bank-name-sub">${esc(fullName)}</span>` : ""}</td>
        <td class="num">${Number(b.close_vnd || 0).toLocaleString("en-US")}</td>
        <td class="num ${r1Cls}">${fmtPct(b.ret_1d, 2, true)}</td>
        <td class="num ${m5Cls}">${fmtPct(b.momentum_5d, 2, true)}</td>
        <td class="num">${b.rsi_14 !== null ? Number(b.rsi_14).toFixed(1) : "N/A"}</td>
        <td class="num ${jCls}"><strong>${Number(b.judge_score).toFixed(3)}</strong></td>
        <td>${actionBadge(b.action)}${vetoChip(b.debate_veto)}${convictionPill(b.conviction_tier, b.conviction_tier_vi)}</td>
        <td class="num"><span class="mini-w-bar"><span class="mini-w-fill" style="width:${barW.toFixed(0)}%"></span></span><strong>${wPct.toFixed(1)}%</strong></td>
        <td class="num">${Number(b.target_shares).toLocaleString("en-US")}</td>
        <td class="num">${fmtVnd(b.est_order_vnd)}</td>
      </tr>
    `;
  }).join("");

  els.banksBody.querySelectorAll(".bank-row").forEach((tr) => {
    const pick = () => {
      state.selectedTicker = tr.dataset.ticker;
      renderTickerQuickRail(state.dashboard);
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
  return `<span class="${cls}">${esc(label || s || "Đã xác minh")}</span>`;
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
        <td><strong class="mono">${esc(b.ticker)}</strong><span class="bank-name-sub">${esc(bankFullName(b.ticker))}</span></td>
        <td class="mono">${esc(f.fiscal_period || "N/A")}</td>
        <td class="mono">${esc(f.announce_date || "N/A")}</td>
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
    ? rules.map((r, i) => `<li><strong>Quy tắc ${i + 1}:</strong> ${esc(r)}</li>`).join("")
    : "<li>Chưa có quy tắc tự học nào được kích hoạt.</li>";
}

async function loadBctcHistory() {
  const tk = els.bctcHistoryTicker?.value || "VCB";
  try {
    const detail = await fetchJson(`/api/ticker/${encodeURIComponent(tk)}?days=30`);
    const quarters = detail.quarters || [];
    if (els.bctcHistoryHint) {
      els.bctcHistoryHint.textContent = `${tk}: ${quarters.length} quý đã xác minh (từ ${quarters[quarters.length - 1]?.fiscal_period || "—"} đến ${quarters[0]?.fiscal_period || "—"})`;
    }
    els.bctcHistoryBody.innerHTML = quarters.length
      ? quarters.map((q) => `
          <tr>
            <td class="mono"><strong>${esc(q.fiscal_period)}</strong></td>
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
            <td class="mono">${esc(ev.ex_date)}</td>
            <td><strong class="mono">${esc(ev.ticker)}</strong></td>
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

function updateChartLegend() {
  if (!els.chartLegend) return;
  if (state.chartMode === "candle") {
    els.chartLegend.innerHTML = `
      <span class="leg-item"><i class="swatch-candle bull"></i> Phiên tăng</span>
      <span class="leg-item"><i class="swatch-candle bear"></i> Phiên giảm</span>
      <span class="leg-item"><i class="dot dot-sma20"></i> TB 20 phiên</span>
      <span class="leg-item"><i class="dot dot-sma50"></i> TB 50 phiên</span>
      <span class="leg-item"><i class="swatch-vol"></i> Khối lượng</span>
    `;
  } else {
    els.chartLegend.innerHTML = `
      <span class="leg-item"><i class="dot dot-close"></i> Giá đóng cửa</span>
      <span class="leg-item"><i class="dot dot-sma20"></i> TB 20 phiên</span>
      <span class="leg-item"><i class="dot dot-sma50"></i> TB 50 phiên</span>
      <span class="leg-item"><i class="swatch-vol"></i> Khối lượng</span>
    `;
  }
}

/* TradingView-style OHLC Candlestick / Line + 40%-opacity Volume Histogram */
function renderPriceSvg(series) {
  const svg = els.priceChart;
  state.chartSeries = series || [];
  els.chartTooltip.classList.add("hidden");
  updateChartLegend();

  const cGrid = cssVar("--chart-grid", "#334155");
  const cLabel = cssVar("--chart-label", "#94A3B8");
  const cBull = cssVar("--chart-bull", "#26A69A");
  const cBear = cssVar("--chart-bear", "#EF5350");
  const cBullFill = cssVar("--chart-bull-fill", "rgba(38, 166, 154, 0.24)");
  const cBullVol = cssVar("--chart-bull-vol", "rgba(38, 166, 154, 0.40)");
  const cBearVol = cssVar("--chart-bear-vol", "rgba(239, 83, 80, 0.40)");
  const cClose = cssVar("--chart-close", "#38BDF8");
  const cSma20 = cssVar("--chart-sma20", "#22C55E");
  const cSma50 = cssVar("--chart-sma50", "#F59E0B");
  const cCross = cssVar("--chart-crosshair", "#CBD5E1");
  const monoFont = cssVar("--font-mono", "monospace");

  if (!series || series.length < 2) {
    svg.innerHTML = `<text x="340" y="155" fill="${cLabel}" font-size="13" text-anchor="middle">Chưa đủ dữ liệu biểu đồ</text>`;
    return;
  }

  const W = 680, H = 310;
  const padL = 60, padR = 14, padT = 16;
  const priceBottom = 216;
  const volTop = 232, volBottom = 282;

  const isCandle = state.chartMode === "candle";
  const priceVals = series.flatMap((p) => {
    if (isCandle) {
      return [p.high ?? p.close, p.low ?? p.close, p.sma20, p.sma50];
    }
    return [p.close, p.sma20, p.sma50];
  }).filter((x) => Number.isFinite(Number(x)) && Number(x) > 0);

  const minV = Math.min(...priceVals) * 0.992;
  const maxV = Math.max(...priceVals) * 1.008 || 1;
  const span = Math.max(1, maxV - minV);
  const maxVol = Math.max(1, ...series.map((p) => Number(p.volume || 0)));

  const plotW = W - padL - padR;
  const stepX = plotW / series.length;
  const xCenter = (i) => padL + (i + 0.5) * stepX;
  const yPrice = (v) => padT + (1 - (Number(v) - minV) / span) * (priceBottom - padT);
  const yVol = (v) => volBottom - (Number(v || 0) / maxVol) * (volBottom - volTop);

  const poly = (key) => series.map((p, i) => `${xCenter(i).toFixed(1)},${yPrice(p[key]).toFixed(1)}`).join(" ");

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const v = minV + (1 - t) * span;
    const y = padT + t * (priceBottom - padT);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${cGrid}" stroke-dasharray="3,3" />
      <text x="${padL - 7}" y="${(y + 4).toFixed(1)}" fill="${cLabel}" font-family="${monoFont}" font-size="10" text-anchor="end">${Math.round(v).toLocaleString("en-US")}</text>
    `;
  }).join("");

  const maxVolLabel = maxVol >= 1_000_000
    ? `${(maxVol / 1_000_000).toFixed(1)}M`
    : `${Math.round(maxVol / 1000)}K`;

  const volBars = series.map((p, i) => {
    const open = Number(p.open ?? p.close);
    const close = Number(p.close);
    const bullish = close >= open;
    const bw = Math.max(2, stepX * 0.64);
    const bx = xCenter(i) - bw / 2;
    const by = yVol(p.volume);
    const bh = Math.max(1, volBottom - by);
    return `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${bullish ? cBullVol : cBearVol}" rx="1" />`;
  }).join("");

  let priceLayer = "";
  if (isCandle) {
    const bw = Math.max(2.5, Math.min(12, stepX * 0.62));
    const candles = series.map((p, i) => {
      const open = Number(p.open ?? p.close);
      const close = Number(p.close);
      const high = Number(p.high ?? Math.max(open, close));
      const low = Number(p.low ?? Math.min(open, close));
      const bullish = close >= open;
      const cx = xCenter(i);
      const yH = yPrice(high);
      const yL = yPrice(low);
      const yO = yPrice(open);
      const yC = yPrice(close);
      const bodyTop = Math.min(yO, yC);
      const bodyH = Math.max(1.5, Math.abs(yC - yO));
      const color = bullish ? cBull : cBear;
      const fill = bullish ? cBullFill : cBear;
      return `
        <line x1="${cx.toFixed(1)}" y1="${yH.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yL.toFixed(1)}" stroke="${color}" stroke-width="1.2" />
        <rect x="${(cx - bw / 2).toFixed(1)}" y="${bodyTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${bodyH.toFixed(1)}" fill="${fill}" stroke="${color}" stroke-width="1.1" rx="0.6" />
      `;
    }).join("");
    priceLayer = `
      ${candles}
      <polyline fill="none" stroke="${cSma50}" stroke-width="1.4" points="${poly("sma50")}" opacity="0.92" />
      <polyline fill="none" stroke="${cSma20}" stroke-width="1.5" points="${poly("sma20")}" opacity="0.95" />
    `;
  } else {
    const closePts = poly("close");
    const areaPts = `${xCenter(0).toFixed(1)},${priceBottom} ${closePts} ${xCenter(series.length - 1).toFixed(1)},${priceBottom}`;
    priceLayer = `
      <defs>
        <linearGradient id="closeAreaGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${cClose}" stop-opacity="0.24"/>
          <stop offset="100%" stop-color="${cClose}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <polygon points="${areaPts}" fill="url(#closeAreaGrad)" />
      <polyline fill="none" stroke="${cSma50}" stroke-width="1.5" points="${poly("sma50")}" />
      <polyline fill="none" stroke="${cSma20}" stroke-width="1.6" points="${poly("sma20")}" />
      <polyline fill="none" stroke="${cClose}" stroke-width="2.2" points="${closePts}" />
    `;
  }

  const firstD = series[0].date;
  const midD = series[Math.floor(series.length / 2)].date;
  const lastD = series[series.length - 1].date;

  svg.innerHTML = `
    ${gridLines}
    <line x1="${padL}" y1="${volTop - 6}" x2="${W - padR}" y2="${volTop - 6}" stroke="${cGrid}" stroke-width="1" />
    <text x="${padL - 7}" y="${volTop + 6}" fill="${cLabel}" font-family="${monoFont}" font-size="9.5" text-anchor="end">KL ${maxVolLabel}</text>
    ${volBars}
    ${priceLayer}
    <line id="chartHoverLine" x1="0" y1="${padT}" x2="0" y2="${volBottom}" stroke="${cCross}" stroke-width="1" stroke-dasharray="3,3" opacity="0"/>
    <circle id="chartHoverDot" cx="0" cy="0" r="4" fill="${cClose}" stroke="#ffffff" stroke-width="1.4" opacity="0"/>
    <text x="${padL}" y="${H - 10}" fill="${cLabel}" font-family="${monoFont}" font-size="10">${firstD}</text>
    <text x="${((padL + W - padR) / 2).toFixed(1)}" y="${H - 10}" fill="${cLabel}" font-family="${monoFont}" font-size="10" text-anchor="middle">${midD}</text>
    <text x="${W - padR}" y="${H - 10}" fill="${cLabel}" font-family="${monoFont}" font-size="10" text-anchor="end">${lastD}</text>
  `;

  const updateHover = (clientX) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const svgX = ((clientX - rect.left) / rect.width) * W;
    const rawIdx = Math.floor((svgX - padL) / stepX);
    const idx = Math.max(0, Math.min(series.length - 1, rawIdx));
    const pt = series[idx];
    if (!pt) return;

    const px = xCenter(idx);
    const py = yPrice(pt.close);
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

    const open = Number(pt.open ?? pt.close);
    const high = Number(pt.high ?? pt.close);
    const low = Number(pt.low ?? pt.close);
    const close = Number(pt.close);
    const dirCls = close >= open ? "pos" : "neg";
    els.chartTooltip.innerHTML = `
      <strong>${esc(pt.date)}</strong> · <span class="${dirCls}">${close >= open ? "Tăng" : "Giảm"}</span><br/>
      Mở ${Math.round(open).toLocaleString("en-US")} · Cao ${Math.round(high).toLocaleString("en-US")} · Thấp ${Math.round(low).toLocaleString("en-US")} · Đóng <strong>${Math.round(close).toLocaleString("en-US")}</strong><br/>
      TB20 ${Math.round(pt.sma20).toLocaleString("en-US")} · TB50 ${Math.round(pt.sma50).toLocaleString("en-US")} · KL ${Number(pt.volume || 0).toLocaleString("en-US")}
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

function renderPriceLevelsStrip(bank) {
  if (!els.detailPriceStrip) return;
  const lv = bank?.price_levels || {};
  if (!lv || !lv.close_vnd) {
    els.detailPriceStrip.innerHTML = "";
    return;
  }

  let tiles = [];
  if (bank.action === "BUY") {
    tiles = [
      {
        cls: "tile-buy",
        label: "Vùng giá mua đề xuất",
        value: `${Math.round(lv.buy_low).toLocaleString("en-US")} – ${Math.round(lv.buy_high).toLocaleString("en-US")}`,
        sub: "Bước giá chuẩn HOSE (VND)",
      },
      {
        cls: "",
        label: "Mục tiêu chốt lời",
        value: fmtVnd(lv.target_px),
        sub: "Theo biên độ biến động 5 phiên",
      },
      {
        cls: "tile-stop",
        label: "Mốc cắt lỗ bảo vệ",
        value: fmtVnd(lv.stop_px),
        sub: "Hạ vị thế nếu thủng mốc này",
      },
    ];
  } else if (bank.action === "REDUCE") {
    tiles = [
      {
        cls: "tile-stop",
        label: "Vùng canh bán / hạ tỷ trọng",
        value: `${Math.round(lv.sell_low).toLocaleString("en-US")} – ${Math.round(lv.sell_high).toLocaleString("en-US")}`,
        sub: "Ưu tiên hạ ở nhịp hồi (VND)",
      },
      {
        cls: "tile-hold",
        label: "Mốc giá đóng cửa",
        value: fmtVnd(lv.close_vnd),
        sub: "Chưa mở vị thế mua mới",
      },
      {
        cls: "tile-stop",
        label: "Hạ dứt khoát nếu thủng",
        value: fmtVnd(lv.reduce_cut_px),
        sub: "Hạn chế rủi ro giảm sâu",
      },
    ];
  } else {
    tiles = [
      {
        cls: "tile-hold",
        label: "Vùng nắm giữ hiện tại",
        value: fmtVnd(lv.close_vnd),
        sub: "Chưa mua đuổi ở giá cao",
      },
      {
        cls: "tile-buy",
        label: "Vùng hỗ trợ cân nhắc gom",
        value: fmtVnd(lv.support_px),
        sub: "Chờ tín hiệu cân bằng giá",
      },
      {
        cls: "tile-stop",
        label: "Hạ tỷ trọng nếu thủng",
        value: fmtVnd(lv.stop_px),
        sub: "Mốc quản trị rủi ro",
      },
    ];
  }

  els.detailPriceStrip.innerHTML = tiles.map((t) => `
    <div class="price-tile ${t.cls}">
      <span class="price-tile-label">${esc(t.label)}</span>
      <strong class="price-tile-value">${esc(t.value)}</strong>
      <span class="price-tile-sub">${esc(t.sub)}</span>
    </div>
  `).join("");
}

function renderProposalBox(bank) {
  if (!els.detailProposalBox) return;
  const actKey = bank.action === "BUY" || bank.action === "REDUCE" ? bank.action : "HOLD";
  els.detailProposalBox.className = `proposal-highlight-box prop-box-${actKey}`;

  const raw = String(bank.proposal_summary || bank.rationale || "").trim();
  if (!raw) {
    els.detailProposalBox.innerHTML = `<p class="hint">Chưa có ghi chú đề xuất cho mã này.</p>`;
    return;
  }
  const splitIdx = raw.indexOf(" Lý do:");
  if (splitIdx >= 0) {
    const planPart = raw.slice(0, splitIdx).trim();
    const reasonPart = raw.slice(splitIdx + " Lý do:".length).trim();
    els.detailProposalBox.innerHTML = `
      <p class="proposal-plan-line">${esc(planPart)}</p>
      <p class="proposal-reason-line"><strong>Lý do:</strong> ${esc(reasonPart)}</p>
    `;
  } else {
    els.detailProposalBox.innerHTML = `<p class="proposal-plan-line">${esc(raw)}</p>`;
  }
}

function renderAgentDetails(bank, detail) {
  if (!bank) return;
  const fullName = bankFullName(bank.ticker);
  const labelTitle = fullName ? `${bank.ticker} — ${fullName}` : bank.ticker;

  els.detailChartTitle.textContent = `${labelTitle} (${detail.days} phiên)`;
  els.detailPriceBadge.textContent = `${fmtVnd(bank.close_vnd)} · RSI14 ${bank.rsi_14 !== null ? Number(bank.rsi_14).toFixed(1) : "N/A"}`;
  els.detailAgentTitle.textContent = `Phân tích chi tiết: ${labelTitle}`;
  els.detailActionBadge.innerHTML = `${actionBadge(bank.action)}${vetoChip(bank.debate_veto)}`;
  if (els.detailConvictionPill) {
    els.detailConvictionPill.innerHTML = convictionPill(bank.conviction_tier, bank.conviction_tier_vi);
  }
  if (els.detailProbBar) {
    const pu = Math.max(0, Number(bank.prob_up_pct ?? 33.3));
    const ps = Math.max(0, Number(bank.prob_sideways_pct ?? 33.3));
    const pd = Math.max(0, Number(bank.prob_down_pct ?? 33.4));
    els.detailProbBar.innerHTML = `
      <div class="prob-3c-head">
        <span><strong>Xác suất 5 phiên tới</strong> (Tổ hợp 3 lớp)</span>
        <span class="mono">${esc(bank.conviction_tier_vi || "Trung bình")}</span>
      </div>
      <div class="prob-3c-track" role="img" aria-label="Xác suất Tăng ${pu.toFixed(1)}%, Đi ngang ${ps.toFixed(1)}%, Giảm ${pd.toFixed(1)}%">
        <span class="prob-seg-up" style="width:${pu.toFixed(1)}%"></span>
        <span class="prob-seg-sw" style="width:${ps.toFixed(1)}%"></span>
        <span class="prob-seg-dn" style="width:${pd.toFixed(1)}%"></span>
      </div>
      <div class="prob-3c-legend mono">
        <span class="pos">Tăng ${pu.toFixed(1)}%</span>
        <span class="neu">Đi ngang ${ps.toFixed(1)}%</span>
        <span class="neg">Giảm ${pd.toFixed(1)}%</span>
      </div>
    `;
  }

  renderPriceLevelsStrip(bank);
  renderProposalBox(bank);

  const factors = [
    { name: "Xu hướng giá (Kỹ thuật)", score: bank.tech_score },
    { name: "Sức khỏe BCTC", score: bank.fund_score },
    { name: "Tin tức & Sự kiện", score: bank.news_score },
    { name: "Tổ hợp 3 lớp (Ensemble 3C)", score: bank.ml_ensemble_3c ?? 0 },
    { name: "Mô hình Logistic", score: bank.ml_logistic_prior },
    { name: "Mô hình MLP", score: bank.ml_mlp_prior },
    { name: "Điểm tổng hợp", score: bank.judge_score },
  ];

  els.agentBars.innerHTML = factors.map((a) => {
    const val = Number(a.score || 0);
    const halfPct = Math.min(50, Math.abs(val) * 50);
    const leftPct = val >= 0 ? 50 : (50 - halfPct);
    const color = val >= 0.05 ? "var(--bull-solid)" : (val <= -0.05 ? "var(--bear-solid)" : "var(--hold-solid)");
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
      const vetoTitle = VETO_VI[dv.veto_severity] || VETO_VI.NONE;
      const dissentHtml = bank.dissent_summary
        ? `<p class="dissent-note">${esc(bank.dissent_summary)}</p>`
        : "";
      els.detailDebateVeto.innerHTML = `
        <h3>Tranh biện phe Mua vs phe Bán (${dv.n_rounds || 2} vòng)</h3>
        ${dissentHtml}
        <div class="debate-cols">
          <div class="debate-card debate-bull">
            <div class="debate-card-head"><span class="pos">Phe Mua</span><span class="mono">${bullPct}%</span></div>
            <p>${esc(dv.bull_thesis || "")}</p>
          </div>
          <div class="debate-card debate-bear">
            <div class="debate-card-head"><span class="neg">Phe Bán / Rủi ro</span><span class="mono">${bearPct}%</span></div>
            <p>${esc(dv.bear_thesis || "")}</p>
          </div>
        </div>
        <div class="veto-banner ${vetoCls}">
          <strong>${esc(vetoTitle)}:</strong> ${esc(dv.veto_rationale || "")}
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
    els.newsTotalHint.textContent = `Hiển thị ${items.length}/${data.total ?? items.length} tin đã lọc trùng lặp và gắn nhãn hiệu lực`;
    els.newsFeedList.innerHTML = items.length
      ? items.map((n) => `
          <article class="news-item">
            <div class="news-meta">
              <strong class="mono">${esc(n.ticker)}</strong>
              <span class="news-pill">${esc(n.source_label || n.source)}</span>
              <span class="mono">Đăng: ${esc(n.pub_date)}</span>
              <span class="mono">Hiệu lực: ${esc(n.effective_date)}</span>
              <span>Loại: ${esc(n.event_type_vi || n.event_type)}</span>
              <span>Sắc thái: ${esc(n.sentiment_vi || n.sentiment)} (${n.sentiment_score ?? 0})</span>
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
  const rawCap = Number(els.capitalInput.value || 0);
  const capStr = String(Math.round(rawCap));
  if (els.capitalPretty) {
    els.capitalPretty.textContent = fmtCapitalPretty(rawCap);
  }
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.cap === capStr);
  });
  const riskVal = els.riskSelect.value;
  document.querySelectorAll(".seg-btn[data-risk]").forEach((btn) => {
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
    renderTickerQuickRail(data);
    renderBctcAndPlaybook(data);
    renderModelEval(data.model_eval);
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
  const loader = appendChatMessage("bot", "Trợ lý · Đang phân tích...", "Đang tổng hợp dữ liệu giá, BCTC và tin tức mới nhất...");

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
        ...getLlmConfig(),
      }),
    });
    loader.remove();
    const tag = res.fallback_used
      ? `Chế độ nhanh (${res.as_of})`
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

/* Synchronized Navigation (Sidebar + Mobile Bottom Nav + Title) */
function activateTab(btn, focusBtn = false) {
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  tabBtns.forEach((b) => {
    const active = b === btn;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
    b.setAttribute("tabindex", active ? "0" : "-1");
  });

  document.querySelectorAll(".bottom-nav-btn").forEach((mBtn) => {
    const active = mBtn.dataset.targetTab === btn.id;
    mBtn.classList.toggle("active", active);
    if (active) mBtn.setAttribute("aria-current", "page");
    else mBtn.removeAttribute("aria-current");
  });

  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
  const targetId = btn.getAttribute("aria-controls");
  document.getElementById(targetId)?.classList.remove("hidden");

  if (els.workspacePageTitle) {
    els.workspacePageTitle.textContent = PAGE_TITLES[btn.id] || "HOSE Banking AI Advisor";
  }

  closeSidebar();
  if (focusBtn) btn.focus();

  if (targetId === "panel-digest") loadDigestPanel();
  if (targetId === "panel-news") loadNewsFeed();
  if (targetId === "panel-bctc") {
    loadBctcHistory();
    loadCorporateEvents();
  }
}

function setupTabs() {
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn, false));
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown" || ev.key === "ArrowRight") {
        ev.preventDefault();
        activateTab(tabBtns[(idx + 1) % tabBtns.length], true);
      } else if (ev.key === "ArrowUp" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        activateTab(tabBtns[(idx - 1 + tabBtns.length) % tabBtns.length], true);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        activateTab(tabBtns[0], true);
      } else if (ev.key === "End") {
        ev.preventDefault();
        activateTab(tabBtns[tabBtns.length - 1], true);
      }
    });
  });

  document.querySelectorAll(".bottom-nav-btn").forEach((mBtn) => {
    mBtn.addEventListener("click", () => {
      const targetTab = document.getElementById(mBtn.dataset.targetTab);
      if (targetTab) {
        activateTab(targetTab, false);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  });
}

async function pollBackgroundSync() {
  try {
    const h = await fetchJson("/api/health");
    updateAutoSyncPill(h.auto_sync, h.synced_at);
    applyLlmDefaults(h.llm_defaults);
    if (h.synced_at && state.lastSyncedAt && h.synced_at !== state.lastSyncedAt) {
      state.lastSyncedAt = h.synced_at;
      await loadDashboard();
      await loadNewsFeed();
      await loadDigestPanel();
      showToast("Hệ thống vừa tự động cập nhật dữ liệu mới nhất.");
    } else if (h.synced_at && !state.lastSyncedAt) {
      state.lastSyncedAt = h.synced_at;
    }
  } catch {
    // Ignore transient polling hiccups
  }
}

function formatProposalMarkup(line) {
  const raw = String(line || "").trim();
  const idx = raw.indexOf(" Lý do:");
  if (idx >= 0) {
    return `<strong>Đề xuất đầu tư:</strong> ${esc(raw.slice(0, idx).trim())}<br/><strong>Lý do:</strong> ${esc(raw.slice(idx + " Lý do:".length).trim())}`;
  }
  return `<strong>Đề xuất đầu tư:</strong> ${esc(raw)}`;
}

async function loadDigestPanel() {
  if (!els.digestStacksGrid) return;
  const days = Number(els.digestDaysSelect?.value || 3);
  const mode = els.digestModeSelect?.value || "auto";
  const cap = Number(els.capitalInput?.value || 500000000);
  const risk = els.riskSelect?.value || "balanced";
  const p0 = els.p0GuardToggle?.checked ? 1 : 0;
  try {
    const llmCfg = getLlmConfig();
    const qsUrl = `/api/digest?days=${days}&mode=${encodeURIComponent(mode)}&capital=${encodeURIComponent(cap)}&risk=${encodeURIComponent(risk)}&p0=${p0}&provider=${encodeURIComponent(llmCfg.provider)}&model=${encodeURIComponent(llmCfg.model)}&ollama_url=${encodeURIComponent(llmCfg.ollama_url)}`;
    const d = await fetchJson(qsUrl);
    const modeTag = d.mode_used === "llm" ? `Phân tích sâu AI (${d.tokens_used || 0} tok)` : "Tóm tắt nhanh (0 token)";
    const totalN = Number(d.total_notifications || 0);
    if (els.digestTabCount) {
      els.digestTabCount.textContent = String(totalN);
      els.digestTabCount.classList.toggle("hidden", totalN <= 0);
    }
    if (els.digestHeadlineHint) {
      const reg = d.regime || {};
      const regVi = REGIME_VI[reg.name] || reg.name || "";
      els.digestHeadlineHint.textContent = `Gom ${totalN} thông báo từ ${(d.stacks || []).length} mã · ${regVi} · [${modeTag}]`;
    }

    const stacks = d.stacks || [];
    els.digestStacksGrid.innerHTML = stacks.length
      ? stacks.map((st) => {
          const fullName = bankFullName(st.ticker);
          const closeVnd = Number(st.close_vnd || 0);
          const retStr = st.ret_1d !== null && st.ret_1d !== undefined ? ` (${fmtPct(st.ret_1d, 1, true)})` : "";
          const priceLine = closeVnd > 0 ? `${closeVnd.toLocaleString("en-US")} VND${retStr} · ` : "";
          const sTitle = String(st.apple_summary_title || "").trim();
          const sBody = String(st.apple_summary_body || "").trim();
          const fullSummary = (sTitle && sBody && !sBody.startsWith(sTitle) && !sTitle.startsWith("Gom "))
            ? `${sTitle}. ${sBody}`
            : (sBody || sTitle);

          const seen = new Set();
          const links = [];
          for (const it of st.raw_items || []) {
            const u = safeUrl(it.url);
            if (u === "#" || seen.has(u)) continue;
            seen.add(u);
            links.push({ url: u, title: it.title || "Xem bài gốc", src: it.source_label || "CafeF" });
            if (links.length >= 2) break;
          }

          const linksHtml = links.length
            ? `<div><span class="digest-block-label">Link bài viết</span><ul class="digest-card-links">${links.map((l) => `<li><a href="${esc(l.url)}" target="_blank" rel="noopener noreferrer">${esc(l.title)} (${esc(l.src)})</a></li>`).join("")}</ul></div>`
            : "";

          return `
            <article class="digest-stack-card">
              <div class="digest-stack-head">
                <div class="digest-stack-ticker">
                  <strong>${esc(st.ticker)}${fullName ? ` — ${esc(fullName)}` : ""}</strong>
                  <small>${esc(priceLine)}Gom ${Number(st.n_notifications || 0)} tin</small>
                </div>
                ${actionBadge(st.action)}
              </div>
              <div>
                <span class="digest-block-label">Ý chính tin tức</span>
                <p class="digest-stack-body">${esc(fullSummary)}</p>
              </div>
              <div class="digest-stack-prop prop-${esc(st.action)}">${formatProposalMarkup(st.proposal_line)}</div>
              ${linksHtml}
            </article>
          `;
        }).join("")
      : `<div class="empty-cell">Chưa có thông báo gom nhóm mới trong khung thời gian đã chọn.</div>`;
  } catch (err) {
    els.digestStacksGrid.innerHTML = `<div class="empty-cell">Lỗi tải bản tin gom nhóm: ${esc(err.message)}</div>`;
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
    els.webPushStatus.textContent = parts.length ? `Đã kết nối (${parts.join(" · ")})` : "Chưa cấu hình kênh gửi điện thoại";
  } catch {
    els.webPushStatus.textContent = "Không đọc được cấu hình gửi điện thoại";
  }
}

/* Event Bindings */
els.sidebarOpenBtn?.addEventListener("click", openSidebar);
els.sidebarCloseBtn?.addEventListener("click", closeSidebar);
els.sidebarScrim?.addEventListener("click", closeSidebar);

els.themeToggleBtn?.addEventListener("click", toggleTheme);
els.applyCfgBtn.addEventListener("click", () => {
  loadDashboard();
  loadDigestPanel();
  closeSidebar();
});
els.capitalInput.addEventListener("input", syncPresetHighlights);
els.riskSelect.addEventListener("change", () => {
  loadDashboard();
  loadDigestPanel();
});
els.p0GuardToggle?.addEventListener("change", () => {
  loadDashboard();
  loadDigestPanel();
});

els.jumpTopPickBtn?.addEventListener("click", () => {
  const top1 = state.dashboard?.banks?.[0];
  if (!top1) return;
  state.selectedTicker = top1.ticker;
  const recTab = document.getElementById("tab-recommend");
  if (recTab) activateTab(recTab, false);
  renderTickerQuickRail(state.dashboard);
  renderBanksTable(state.dashboard);
  loadTickerDetail(top1.ticker);
  els.detailSection?.scrollIntoView({ behavior: "smooth", block: "start" });
});

els.askBankAiBtn?.addEventListener("click", () => {
  const tk = state.selectedTicker || state.dashboard?.banks?.[0]?.ticker;
  if (!tk) return;
  sendChat(`Phân tích chi tiết và đề xuất vùng giá mua/bán cho mã ${tk} hiện tại.`);
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.capitalInput.value = btn.dataset.cap;
    loadDashboard();
    loadDigestPanel();
  });
});

document.querySelectorAll(".seg-btn[data-risk]").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.riskSelect.value = btn.dataset.risk;
    loadDashboard();
    loadDigestPanel();
  });
});

document.querySelectorAll(".chart-mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.chartMode = btn.dataset.mode === "line" ? "line" : "candle";
    document.querySelectorAll(".chart-mode-btn").forEach((b) => {
      const act = b === btn;
      b.classList.toggle("active", act);
      b.setAttribute("aria-pressed", act ? "true" : "false");
    });
    if (state.chartSeries.length >= 2) {
      renderPriceSvg(state.chartSeries);
    }
  });
});

document.querySelectorAll(".filter-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.actionFilter = btn.dataset.actFilter || "ALL";
    document.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("active", b === btn));
    renderBanksTable(state.dashboard);
  });
});

document.querySelectorAll("th.sortable").forEach((th) => {
  const doSort = () => {
    const key = th.dataset.sort;
    if (!key) return;
    if (state.sortKey === key) {
      state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
    } else {
      state.sortKey = key;
      state.sortDir = key === "rank" ? "asc" : "desc";
    }
    renderBanksTable(state.dashboard);
  };
  th.addEventListener("click", doSort);
  th.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      doSort();
    }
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
    renderTickerQuickRail(res.state);
    renderBctcAndPlaybook(res.state);
    renderModelEval(res.state?.model_eval);
    await loadTickerDetail(state.selectedTicker);
    await loadNewsFeed();
    await loadDigestPanel();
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
  els.webPushPreviewBox.innerHTML = `<p class="hint">Đang dựng bản xem trước các thẻ gửi điện thoại...</p>`;
  try {
    const days = Number(els.digestDaysSelect?.value || 3);
    const mode = els.digestModeSelect?.value || "auto";
    const cap = Number(els.capitalInput?.value || 500000000);
    const risk = els.riskSelect?.value || "balanced";
    const p0 = els.p0GuardToggle?.checked ? 1 : 0;
    const llmCfg = getLlmConfig();
    const pv = await fetchJson(`/api/push/preview?days=${days}&mode=${encodeURIComponent(mode)}&capital=${encodeURIComponent(cap)}&risk=${encodeURIComponent(risk)}&p0=${p0}&provider=${encodeURIComponent(llmCfg.provider)}&model=${encodeURIComponent(llmCfg.model)}&ollama_url=${encodeURIComponent(llmCfg.ollama_url)}`);
    const cards = pv.cards || [];
    if (cards.length) {
      els.webPushPreviewBox.innerHTML = `
        <div class="preview-cards-grid">
          ${cards.map((c) => {
            const lnks = (c.links || [])
              .map((l) => `<li><a href="${esc(safeUrl(l.url))}" target="_blank" rel="noopener noreferrer">${esc(l.title)} (${esc(l.source_label)})</a></li>`)
              .join("");
            return `
              <article class="preview-phone-card">
                <div class="preview-phone-head">
                  <span>${esc(c.title)}</span>
                  <span class="byte-badge">${Number(c.bytes_utf8 || 0).toLocaleString("en-US")} B</span>
                </div>
                <p class="preview-phone-body">${esc(c.body)}</p>
                ${lnks ? `<ul class="digest-card-links">${lnks}</ul>` : ""}
              </article>
            `;
          }).join("")}
        </div>
      `;
    } else {
      els.webPushPreviewBox.innerHTML = `<p class="preview-phone-body"><strong>${esc(pv.title || "")}</strong>\n${esc(pv.body || "")}</p>`;
    }
  } catch (err) {
    els.webPushPreviewBox.innerHTML = `<p class="hint">Lỗi tải xem trước: ${esc(err.message)}</p>`;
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
        ...getLlmConfig(),
      }),
    });
    showToast(res.message || "Đã gửi các thẻ phân tích về điện thoại.");
  } catch (err) {
    showToast(err.message || "Chưa cấu hình kênh gửi điện thoại.", true);
    els.digestPushDrawer?.classList.remove("hidden");
  } finally {
    els.digestSendMobileBtn.disabled = false;
  }
});

els.chatFab.addEventListener("click", () => {
  if (els.chatPopover.classList.contains("hidden")) openChat();
  else closeChat();
});
els.chatCloseBtn.addEventListener("click", closeChat);
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") {
    if (!els.chatPopover.classList.contains("hidden")) {
      closeChat();
    } else if (els.sidebarDrawer?.classList.contains("open")) {
      closeSidebar();
    }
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

els.aiProviderSelect?.addEventListener("change", () => {
  if (els.aiModelInput) {
    if (els.aiProviderSelect.value === "ollama" && els.aiModelInput.value === "gemini-3.1-flash-lite") {
      els.aiModelInput.value = "qwen2.5:14b";
    } else if (els.aiProviderSelect.value === "gemini" && els.aiModelInput.value.startsWith("qwen")) {
      els.aiModelInput.value = "gemini-3.1-flash-lite";
    }
  }
  saveLlmConfig();
});
els.aiModelInput?.addEventListener("change", saveLlmConfig);
els.ollamaUrlInput?.addEventListener("change", saveLlmConfig);

els.colabImportBtn?.addEventListener("click", () => {
  els.colabZipInput?.click();
});

els.colabZipInput?.addEventListener("change", async () => {
  const file = els.colabZipInput?.files?.[0];
  if (!file) return;
  els.colabImportBtn.disabled = true;
  try {
    const res = await fetch("/api/colab/import-output", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: file,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    await loadDashboard();
    await loadNewsFeed();
    await loadDigestPanel();
    showToast(data.message || `Đã nhập ${data.extracted_count} file output từ Colab.`);
  } catch (err) {
    showToast(`Nhập output Colab thất bại: ${err.message}`, true);
  } finally {
    els.colabImportBtn.disabled = false;
    els.colabZipInput.value = "";
  }
});

/* Initial Boot */
initTheme();
initLlmConfig();
setupTabs();
loadDashboard();
loadDigestPanel();
loadWebPushConfig();
loadNewsFeed();
loadBctcHistory();
loadCorporateEvents();
pollBackgroundSync();
window.setInterval(pollBackgroundSync, 20000);
