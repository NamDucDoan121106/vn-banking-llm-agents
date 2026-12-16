const state = {
  dashboard: null,
  selectedTicker: null,
  chatHistory: [],
  activeTab: "recommend",
  newsTimer: null,
};

const els = {
  capitalInput: document.getElementById("capitalInput"),
  riskSelect: document.getElementById("riskSelect"),
  p0GuardToggle: document.getElementById("p0GuardToggle"),
  applyCfgBtn: document.getElementById("applyCfgBtn"),
  syncBtn: document.getElementById("syncBtn"),
  syncMeta: document.getElementById("syncMeta"),
  statusToast: document.getElementById("statusToast"),
  kpiDate: document.getElementById("kpiDate"),
  kpiSource: document.getElementById("kpiSource"),
  kpiRegime: document.getElementById("kpiRegime"),
  kpiVniStats: document.getElementById("kpiVniStats"),
  kpiInvested: document.getElementById("kpiInvested"),
  kpiCashReserve: document.getElementById("kpiCashReserve"),
  kpiCorpus: document.getElementById("kpiCorpus"),
  kpiBctcCoverage: document.getElementById("kpiBctcCoverage"),
  banksBody: document.getElementById("banksBody"),
  detailChartTitle: document.getElementById("detailChartTitle"),
  detailPriceBadge: document.getElementById("detailPriceBadge"),
  priceChart: document.getElementById("priceChart"),
  detailAgentTitle: document.getElementById("detailAgentTitle"),
  detailActionBadge: document.getElementById("detailActionBadge"),
  agentBars: document.getElementById("agentBars"),
  detailRationale: document.getElementById("detailRationale"),
  detailTickerNews: document.getElementById("detailTickerNews"),
  newsTickerFilter: document.getElementById("newsTickerFilter"),
  newsMatFilter: document.getElementById("newsMatFilter"),
  newsSearchInput: document.getElementById("newsSearchInput"),
  newsFeedList: document.getElementById("newsFeedList"),
  bctcBody: document.getElementById("bctcBody"),
  playbookList: document.getElementById("playbookList"),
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

function showToast(text, isError = false) {
  els.statusToast.textContent = text;
  els.statusToast.style.borderColor = isError ? "var(--accent-sell)" : "var(--accent-info)";
  els.statusToast.classList.remove("hidden");
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => els.statusToast.classList.add("hidden"), 6500);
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

function renderKpis(d) {
  const reg = d.regime || {};
  const alloc = d.allocation_summary || {};
  const man = d.manifest || {};
  const ohlcv = man.ohlcv || {};
  const news = man.news || {};
  const fund = man.fundamentals || {};

  els.syncMeta.textContent = d.synced_at ? `Đồng bộ: ${d.synced_at.slice(0, 19).replace("T", " ")}` : "Chế độ offline";
  els.kpiDate.textContent = d.as_of || "N/A";
  els.kpiSource.textContent = d.data_source_mode === "live" ? "Nguồn: CafeF Live + BCTC PIT" : "Nguồn: Dữ liệu nghiên cứu BM02";

  els.kpiRegime.textContent = `${reg.name || "N/A"} (${reg.adjusted_max_exposure_pct ?? 0}% Cap)`;
  els.kpiVniStats.textContent = `VNI ${reg.vni_close ?? "—"} · Mom20 ${fmtPct(reg.vni_momentum_20d, 2, true)} · P0 Cap ${reg.p0_vol_target_cap_pct ?? reg.base_max_exposure_pct ?? 0}%`;

  els.kpiInvested.textContent = `${alloc.invested_pct ?? 0}% (${fmtVnd(alloc.invested_vnd)})`;
  els.kpiCashReserve.textContent = `Tiền mặt giữ: ${alloc.cash_pct ?? 0}% (${fmtVnd(alloc.cash_reserve_vnd)})`;

  els.kpiCorpus.textContent = `${(ohlcv.total_rows || 0).toLocaleString("en-US")} giá · ${(news.total_live_news_rows || 0).toLocaleString("en-US")} tin`;
  els.kpiBctcCoverage.textContent = `BCTC: ${fund.eligible_rows ?? 0}/${fund.total_rows ?? 56} kỳ PIT hợp lệ`;

  if (d.disclaimer) els.disclaimerFooter.textContent = d.disclaimer;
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
        <td class="num"><strong>${Number(b.actual_weight_pct).toFixed(1)}%</strong></td>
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

function renderBctcAndPlaybook(d) {
  const banks = d.banks || [];
  els.bctcBody.innerHTML = banks.map((b) => {
    const f = b.fundamental || {};
    return `
      <tr>
        <td><strong>${esc(b.ticker)}</strong></td>
        <td>${esc(f.fiscal_period || "N/A")}</td>
        <td>${esc(f.announce_date || "N/A")}</td>
        <td>${esc(f.pit_status || b.fund_pit_status || "N/A")}</td>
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

function renderPriceSvg(series) {
  const svg = els.priceChart;
  if (!series || series.length < 2) {
    svg.innerHTML = `<text x="320" y="110" fill="#98a6b8" font-size="13" text-anchor="middle">Chưa đủ dữ liệu biểu đồ</text>`;
    return;
  }
  const W = 640, H = 220, padL = 56, padR = 14, padT = 14, padB = 26;
  const vals = series.flatMap((p) => [p.close, p.sma20, p.sma50]).filter((x) => Number.isFinite(x));
  const minV = Math.min(...vals) * 0.99;
  const maxV = Math.max(...vals) * 1.01 || 1;
  const span = Math.max(1, maxV - minV);
  const xPos = (i) => padL + (i / (series.length - 1)) * (W - padL - padR);
  const yPos = (v) => padT + (1 - (v - minV) / span) * (H - padT - padB);
  const poly = (key) => series.map((p, i) => `${xPos(i).toFixed(1)},${yPos(p[key]).toFixed(1)}`).join(" ");

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const v = minV + (1 - t) * span;
    const y = padT + t * (H - padT - padB);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#273244" stroke-dasharray="3,3" />
      <text x="${padL - 6}" y="${(y + 4).toFixed(1)}" fill="#98a6b8" font-size="10" text-anchor="end">${Math.round(v).toLocaleString("en-US")}</text>
    `;
  }).join("");

  const firstD = series[0].date;
  const midD = series[Math.floor(series.length / 2)].date;
  const lastD = series[series.length - 1].date;

  svg.innerHTML = `
    ${gridLines}
    <polyline fill="none" stroke="#f59e0b" stroke-width="1.5" points="${poly("sma50")}" />
    <polyline fill="none" stroke="#22c55e" stroke-width="1.6" points="${poly("sma20")}" />
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${poly("close")}" />
    <text x="${padL}" y="${H - 6}" fill="#98a6b8" font-size="10">${firstD}</text>
    <text x="${((padL + W - padR) / 2).toFixed(1)}" y="${H - 6}" fill="#98a6b8" font-size="10" text-anchor="middle">${midD}</text>
    <text x="${W - padR}" y="${H - 6}" fill="#98a6b8" font-size="10" text-anchor="end">${lastD}</text>
  `;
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
    const pct = Math.min(100, Math.abs(val) * 100);
    const color = val >= 0.05 ? "var(--accent-buy)" : (val <= -0.05 ? "var(--accent-sell)" : "var(--accent-hold)");
    return `
      <div class="agent-bar-row">
        <span>${esc(a.name)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(0)}%;background:${color};"></div></div>
        <span class="num">${val >= 0 ? "+" : ""}${val.toFixed(3)}</span>
      </div>
    `;
  }).join("");

  const tNews = detail.news || [];
  els.detailTickerNews.innerHTML = tNews.length
    ? tNews.slice(0, 4).map((n) => `
        <li>
          <a href="${esc(n.url)}" target="_blank" rel="noopener noreferrer">${esc(n.title)}</a>
          <span class="hint">(${esc(n.pub_date)} · ${esc(n.sentiment)})</span>
        </li>
      `).join("")
    : `<li class="hint">Chưa có tin trọng yếu gần đây cho ${esc(bank.ticker)}.</li>`;
}

async function loadTickerDetail(ticker) {
  if (!ticker) return;
  try {
    const detail = await fetchJson(`/api/ticker/${encodeURIComponent(ticker)}?days=90`);
    const bank = (state.dashboard?.banks || []).find((b) => b.ticker === ticker);
    renderPriceSvg(detail.series || []);
    renderAgentDetails(bank, detail);
  } catch (err) {
    showToast(`Không tải được chi tiết ${ticker}: ${err.message}`, true);
  }
}

async function loadNewsFeed() {
  const ticker = els.newsTickerFilter.value;
  const mat = els.newsMatFilter.value;
  const q = els.newsSearchInput.value.trim();
  const url = `/api/news?ticker=${encodeURIComponent(ticker)}&materiality=${encodeURIComponent(mat)}&q=${encodeURIComponent(q)}&limit=30`;
  try {
    const data = await fetchJson(url);
    const items = data.items || [];
    els.newsFeedList.innerHTML = items.length
      ? items.map((n) => `
          <article class="news-item">
            <div class="news-meta">
              <strong>${esc(n.ticker)}</strong>
              <span>Đăng: ${esc(n.pub_date)}</span>
              <span>Hiệu lực PIT: ${esc(n.effective_date)}</span>
              <span>Loại: ${esc(n.event_type)}</span>
              <span>Cảm xúc: ${esc(n.sentiment)} (${n.sentiment_score ?? 0})</span>
              <span>Trọng yếu: ${esc(n.materiality)}</span>
            </div>
            <a class="news-title-link" href="${esc(n.url)}" target="_blank" rel="noopener noreferrer">${esc(n.title)}</a>
            ${n.summary_en ? `<p class="news-summary">${esc(n.summary_en)}</p>` : ""}
          </article>
        `).join("")
      : `<div class="empty-cell">Không tìm thấy tin tức phù hợp bộ lọc.</div>`;
  } catch (err) {
    els.newsFeedList.innerHTML = `<div class="empty-cell">Lỗi tải tin tức: ${esc(err.message)}</div>`;
  }
}

async function loadDashboard() {
  const cap = Number(els.capitalInput.value || 500000000);
  const risk = els.riskSelect.value || "balanced";
  const p0 = els.p0GuardToggle?.checked ? 1 : 0;
  try {
    const data = await fetchJson(`/api/state?capital=${encodeURIComponent(cap)}&risk=${encodeURIComponent(risk)}&p0=${p0}`);
    state.dashboard = data;
    renderKpis(data);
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
    ? `<div class="msg-citations"><strong>Nguồn dẫn:</strong> ${citations.map((c) => `<a href="${esc(c.url)}" target="_blank" rel="noopener noreferrer">[${esc(c.ticker)} ${esc(c.pub_date)}]</a>`).join(" · ")}</div>`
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

async function sendChat(questionText) {
  const msg = String(questionText || "").trim();
  if (!msg) return;
  appendChatMessage("user", "Bạn", msg);
  els.chatInput.value = "";
  els.chatSendBtn.disabled = true;
  const loader = appendChatMessage("bot", "Chatbot · Đang phân tích...", "Đang tổng hợp dữ liệu OHLCV, BCTC PIT và tin tức CafeF...");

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
    });
  });
}

els.applyCfgBtn.addEventListener("click", loadDashboard);
els.riskSelect.addEventListener("change", loadDashboard);
els.p0GuardToggle?.addEventListener("change", loadDashboard);
els.syncBtn.addEventListener("click", async () => {
  els.syncBtn.disabled = true;
  els.syncBtn.textContent = "Đang thu thập dữ liệu...";
  try {
    const res = await fetchJson("/api/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: els.useLlmToggle.checked ? "llm_compact" : "online_hedge",
        max_new_news: 15,
        capital: Number(els.capitalInput.value || 500000000),
        risk: els.riskSelect.value || "balanced",
        p0_guard: Boolean(els.p0GuardToggle?.checked),
      }),
    });
    state.dashboard = res.state;
    renderKpis(res.state);
    renderBanksTable(res.state);
    renderBctcAndPlaybook(res.state);
    await loadTickerDetail(state.selectedTicker);
    await loadNewsFeed();
    showToast(res.message || "Đã đồng bộ dữ liệu Internet mới nhất.");
  } catch (err) {
    showToast(`Đồng bộ thất bại: ${err.message}`, true);
  } finally {
    els.syncBtn.disabled = false;
    els.syncBtn.innerHTML = `<span aria-hidden="true">↻</span> Cập nhật dữ liệu Internet`;
  }
});

els.newsTickerFilter.addEventListener("change", loadNewsFeed);
els.newsMatFilter.addEventListener("change", loadNewsFeed);
els.newsSearchInput.addEventListener("input", () => {
  window.clearTimeout(state.newsTimer);
  state.newsTimer = window.setTimeout(loadNewsFeed, 250);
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
