(() => {
  if (document.getElementById("cafef-ai-digest-root")) return;

  const host = document.createElement("div");
  host.id = "cafef-ai-digest-root";
  document.documentElement.appendChild(host);
  const shadow = host.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    .fab {
      position: fixed;
      right: 18px;
      bottom: 18px;
      z-index: 2147483646;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      border: 1px solid rgba(167, 139, 250, 0.55);
      border-radius: 999px;
      padding: 9px 14px;
      font: 600 12.5px/1 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #f8fafc;
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(49, 46, 129, 0.92));
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
      backdrop-filter: blur(14px);
      cursor: pointer;
    }
    .fab:hover { transform: translateY(-1px); }
    .panel {
      position: fixed;
      right: 18px;
      bottom: 66px;
      z-index: 2147483646;
      width: 348px;
      max-height: 490px;
      overflow-y: auto;
      border-radius: 16px;
      padding: 12px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #f8fafc;
      background: rgba(11, 17, 32, 0.94);
      border: 1px solid rgba(148, 163, 184, 0.25);
      box-shadow: 0 18px 44px rgba(0, 0, 0, 0.55);
      backdrop-filter: blur(16px);
    }
    .hidden { display: none !important; }
    .head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .title { font-size: 13px; font-weight: 700; }
    .close { border: 0; background: transparent; color: #94a3b8; font-size: 16px; cursor: pointer; }
    .tabs { display: flex; gap: 6px; margin-bottom: 8px; }
    .tab {
      flex: 1;
      border: 1px solid rgba(148, 163, 184, 0.2);
      background: rgba(30, 41, 59, 0.65);
      color: #cbd5e1;
      border-radius: 9px;
      padding: 5px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .tab.active {
      background: rgba(56, 189, 248, 0.2);
      border-color: rgba(56, 189, 248, 0.5);
      color: #f8fafc;
    }
    .card {
      background: rgba(30, 41, 59, 0.72);
      border: 1px solid rgba(148, 163, 184, 0.18);
      border-radius: 12px;
      padding: 9px 10px;
      margin-bottom: 8px;
    }
    .card h4 { margin: 0 0 4px 0; font-size: 12px; line-height: 1.3; }
    .card p { margin: 0; font-size: 11.5px; color: #cbd5e1; line-height: 1.4; }
    .prop {
      margin-top: 7px;
      padding: 6px 8px;
      border-radius: 9px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid rgba(56, 189, 248, 0.35);
      background: rgba(56, 189, 248, 0.12);
      color: #e0f2fe;
    }
    .prop.BUY { background: rgba(16, 185, 129, 0.16); border-color: rgba(16, 185, 129, 0.4); color: #6ee7b7; }
    .prop.HOLD { background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.4); color: #fde68a; }
    .prop.REDUCE { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.4); color: #fda4af; }
    .actions { display: flex; gap: 6px; margin-top: 6px; }
    .btn {
      flex: 1;
      border: 0;
      border-radius: 9px;
      padding: 6px 8px;
      font-size: 11px;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-push { background: linear-gradient(135deg, #38bdf8, #34d399); color: #0b1120; }
    .btn-dash { background: rgba(51, 65, 85, 0.9); color: #f8fafc; }
    .status { font-size: 11px; color: #94a3b8; margin-top: 6px; text-align: center; }
  `;
  shadow.appendChild(style);

  const wrap = document.createElement("div");
  wrap.innerHTML = `
    <div id="panel" class="panel hidden">
      <div class="head">
        <span class="title">✨ CafeF AI Digest</span>
        <button id="closeBtn" class="close" aria-label="Đóng">×</button>
      </div>
      <div class="tabs">
        <button id="tabPage" class="tab active">Bài đang đọc</button>
        <button id="tabDigest" class="tab">Gom tin 3N</button>
      </div>
      <div id="body">Đang tải tóm tắt...</div>
      <div class="actions">
        <button id="pushBtn" class="btn btn-push">📱 Gửi về ĐT</button>
        <button id="dashBtn" class="btn btn-dash">Mở Dashboard</button>
      </div>
      <div id="status" class="status"></div>
    </div>
    <button id="fab" class="fab"><span>✨</span><span>CafeF AI</span></button>
  `;
  shadow.appendChild(wrap);

  const panel = shadow.getElementById("panel");
  const fab = shadow.getElementById("fab");
  const closeBtn = shadow.getElementById("closeBtn");
  const tabPage = shadow.getElementById("tabPage");
  const tabDigest = shadow.getElementById("tabDigest");
  const body = shadow.getElementById("body");
  const pushBtn = shadow.getElementById("pushBtn");
  const dashBtn = shadow.getElementById("dashBtn");
  const statusEl = shadow.getElementById("status");

  const esc = (v) => String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

  const sendMsg = (payload) => new Promise((resolve) => {
    chrome.runtime.sendMessage(payload, (resp) => {
      if (chrome.runtime.lastError) resolve({ ok: false, error: chrome.runtime.lastError.message });
      else resolve(resp || { ok: false, error: "Không nhận được phản hồi." });
    });
  });

  function extractArticle() {
    const h1 = document.querySelector("h1")?.innerText?.trim() || "";
    const metaDesc = document.querySelector('meta[name="description"]')?.content?.trim() || "";
    const artEl = document.querySelector(".detail-content, .contentdetail, #mainContent, article");
    const artText = (artEl?.innerText || "").replace(/\s+/g, " ").trim().slice(0, 1100);
    return {
      title: h1 || document.title || "",
      snippet: (metaDesc ? `${metaDesc} ` : "") + artText,
      url: location.href,
    };
  }

  async function loadPageSummary() {
    body.innerHTML = `<div class="card"><p>Đang tóm tắt bài viết CafeF hiện tại...</p></div>`;
    const art = extractArticle();
    const res = await sendMsg({ type: "ANALYZE_PAGE", ...art, mode: "auto" });
    if (!res.ok) {
      body.innerHTML = `<div class="card"><h4>Chưa nối backend</h4><p>Hãy chạy <code>python -m src.web.server</code> để bật tóm tắt & đề xuất đầu tư.</p></div>`;
      return;
    }
    const d = res.data || {};
    const prop = d.investment_proposal;
    const propHtml = prop
      ? `<div class="prop ${esc(prop.action)}">💡 ${esc(prop.line)}</div>`
      : `<div class="prop">Chưa phát hiện mã ngân hàng BM02 cụ thể trong trang này.</div>`;
    body.innerHTML = `
      <div class="card">
        <h4>${esc(d.summary_title)}</h4>
        <p>${esc(d.summary_body)}</p>
        ${propHtml}
      </div>
    `;
  }

  async function loadDigestStacks() {
    body.innerHTML = `<div class="card"><p>Đang gom thông báo CafeF...</p></div>`;
    const res = await sendMsg({ type: "FETCH_DIGEST", days: 3, mode: "auto" });
    if (!res.ok) {
      body.innerHTML = `<div class="card"><p>Lỗi kết nối backend: ${esc(res.error)}</p></div>`;
      return;
    }
    const stacks = res.data?.stacks || [];
    body.innerHTML = stacks.slice(0, 4).map((st) => `
      <div class="card">
        <h4>${esc(st.ticker)} · Gom ${Number(st.n_notifications || 0)} tin — ${esc(st.apple_summary_title)}</h4>
        <p>${esc(st.apple_summary_body)}</p>
        <div class="prop ${esc(st.action)}">💡 ${esc(st.proposal_line)}</div>
      </div>
    `).join("") || `<div class="card"><p>Chưa có thông báo mới.</p></div>`;
  }

  fab.addEventListener("click", () => {
    const opening = panel.classList.toggle("hidden") === false;
    if (opening) loadPageSummary();
  });
  closeBtn.addEventListener("click", () => panel.classList.add("hidden"));
  tabPage.addEventListener("click", () => {
    tabPage.classList.add("active");
    tabDigest.classList.remove("active");
    loadPageSummary();
  });
  tabDigest.addEventListener("click", () => {
    tabDigest.classList.add("active");
    tabPage.classList.remove("active");
    loadDigestStacks();
  });
  dashBtn.addEventListener("click", () => sendMsg({ type: "OPEN_DASHBOARD" }));
  pushBtn.addEventListener("click", async () => {
    statusEl.textContent = "Đang gửi về điện thoại...";
    const res = await sendMsg({ type: "PUSH_MOBILE", days: 3, mode: "auto", force: true });
    statusEl.textContent = res.ok ? (res.data?.message || "Đã gửi!") : `Lỗi: ${res.error}`;
  });
})();
