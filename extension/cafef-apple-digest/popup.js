const state = {
  days: 3,
  mode: "auto",
  digest: null,
};

const els = {
  statusMeta: document.getElementById("statusMeta"),
  execHeadline: document.getElementById("execHeadline"),
  modeBadge: document.getElementById("modeBadge"),
  modeSelect: document.getElementById("modeSelect"),
  stacksContainer: document.getElementById("stacksContainer"),
  toast: document.getElementById("toast"),
  syncBtn: document.getElementById("syncBtn"),
  openWebBtn: document.getElementById("openWebBtn"),
  pushDrawerBtn: document.getElementById("pushDrawerBtn"),
  pushDrawer: document.getElementById("pushDrawer"),
  pushStatusTag: document.getElementById("pushStatusTag"),
  ntfyTopicInput: document.getElementById("ntfyTopicInput"),
  tgTokenInput: document.getElementById("tgTokenInput"),
  tgChatInput: document.getElementById("tgChatInput"),
  autoPushCheck: document.getElementById("autoPushCheck"),
  savePushBtn: document.getElementById("savePushBtn"),
  closePushBtn: document.getElementById("closePushBtn"),
  previewPushBtn: document.getElementById("previewPushBtn"),
  pushPreviewBox: document.getElementById("pushPreviewBox"),
  sendMobileBtn: document.getElementById("sendMobileBtn"),
};

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeUrl(url) {
  const s = String(url || "").trim();
  return /^https?:\/\//i.test(s) ? s : "#";
}

function showToast(msg, isErr = false) {
  els.toast.textContent = msg;
  els.toast.classList.toggle("error", Boolean(isErr));
  els.toast.classList.remove("hidden");
  setTimeout(() => els.toast.classList.add("hidden"), 4200);
}

function sendMsg(payload) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage(payload, (resp) => {
      if (chrome.runtime.lastError) {
        resolve({ ok: false, error: chrome.runtime.lastError.message });
      } else {
        resolve(resp || { ok: false, error: "Không nhận được phản hồi từ background." });
      }
    });
  });
}

function prioLabel(p) {
  if (p === "HIGH") return "Ưu tiên cao";
  if (p === "MEDIUM") return "Theo dõi";
  return "Ổn định";
}

function modeLabel(m, tok) {
  if (m === "llm") return `Gemini AI · ${tok || 0} tok`;
  if (m === "rule_fallback") return "0-Token (Fallback)";
  return "0-Token Nhanh";
}

function renderDigest(digest) {
  state.digest = digest;
  els.execHeadline.textContent = digest.executive_headline || "Không có thông báo mới.";
  els.modeBadge.textContent = modeLabel(digest.mode_used, digest.tokens_used);
  const fbNote = digest.window_fallback_used ? " · mở rộng 7N" : "";
  els.statusMeta.textContent = `Cập nhật ${digest.as_of || "—"} · ${digest.total_notifications || 0} tin${fbNote}`;

  const stacks = digest.stacks || [];
  if (!stacks.length) {
    els.stacksContainer.innerHTML = `<div class="empty-state">Chưa có thông báo mới trong khung thời gian này.</div>`;
    return;
  }

  els.stacksContainer.innerHTML = stacks.map((st, idx) => {
    const layered = Number(st.n_notifications || 0) >= 2 ? " layered" : "";
    const rawItems = st.raw_items || [];
    const listHtml = rawItems.length
      ? `
        <button type="button" class="expand-btn" data-idx="${idx}">▸ Xem ${rawItems.length} tin gốc đã gom</button>
        <ul class="raw-list hidden" id="raw-${idx}">
          ${rawItems.map((it) => `<li><a href="${esc(safeUrl(it.url))}" target="_blank" rel="noopener noreferrer">${esc(it.title)}</a> <span>(${esc(it.source_label)} · ${esc(it.pub_date)})</span></li>`).join("")}
        </ul>
      `
      : "";

    return `
      <article class="stack-card${layered}">
        <div class="stack-top">
          <div class="stack-id">
            <span class="ticker-pill">${esc(st.ticker)}</span>
            <span class="count-pill">Gom ${Number(st.n_notifications || 0)} thông báo</span>
          </div>
          <span class="prio-pill prio-${esc(st.priority)}">${prioLabel(st.priority)}</span>
        </div>
        <h2 class="stack-title">${esc(st.apple_summary_title)}</h2>
        <p class="stack-body">${esc(st.apple_summary_body)}</p>
        <div class="proposal-bar prop-${esc(st.action)}">💡 ${esc(st.proposal_line)}</div>
        ${listHtml}
      </article>
    `;
  }).join("");

  els.stacksContainer.querySelectorAll(".expand-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = btn.dataset.idx;
      const ul = document.getElementById(`raw-${idx}`);
      if (!ul) return;
      const hidden = ul.classList.toggle("hidden");
      btn.textContent = hidden
        ? btn.textContent.replace("▾ Ẩn", "▸ Xem")
        : btn.textContent.replace("▸ Xem", "▾ Ẩn");
    });
  });
}

async function loadDigest() {
  els.statusMeta.textContent = "Đang gom & tóm tắt thông báo...";
  const res = await sendMsg({ type: "FETCH_DIGEST", days: state.days, mode: state.mode });
  if (!res.ok) {
    els.statusMeta.textContent = "Chưa nối server 127.0.0.1:8501";
    els.execHeadline.textContent = "Hãy khởi chạy backend Web App để extension lấy dữ liệu CafeF & Multi-Agent.";
    els.stacksContainer.innerHTML = `<div class="empty-state">Lỗi: ${esc(res.error)}<br/><br/>Chạy lệnh:<br/><code>python -m src.web.server</code></div>`;
    return;
  }
  renderDigest(res.data);
}

async function loadPushConfig() {
  const res = await sendMsg({ type: "GET_PUSH_CONFIG" });
  if (!res.ok) return;
  const c = res.data || {};
  els.ntfyTopicInput.value = c.ntfy_topic || "";
  els.autoPushCheck.checked = Boolean(c.auto_push_on_sync);
  const connected = Boolean(c.ntfy_configured || c.telegram_configured);
  els.pushStatusTag.textContent = connected
    ? (c.ntfy_configured && c.telegram_configured ? "ntfy + TG" : (c.ntfy_configured ? "ntfy OK" : "Telegram OK"))
    : "Chưa nối";
}

function bindEvents() {
  document.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.days = Number(btn.dataset.days || 3);
      loadDigest();
    });
  });

  els.modeSelect.addEventListener("change", () => {
    state.mode = els.modeSelect.value;
    loadDigest();
  });

  els.openWebBtn.addEventListener("click", () => sendMsg({ type: "OPEN_DASHBOARD" }));

  els.syncBtn.addEventListener("click", async () => {
    els.syncBtn.disabled = true;
    showToast("Đang đồng bộ tin CafeF & BCTC mới nhất...");
    const res = await sendMsg({ type: "SYNC_NOW", days: state.days, mode: state.mode });
    els.syncBtn.disabled = false;
    if (!res.ok) {
      showToast(`Đồng bộ lỗi: ${res.error}`, true);
      return;
    }
    if (res.data?.digest) renderDigest(res.data.digest);
    showToast("Đã cập nhật thông báo & đề xuất mới nhất!");
  });

  els.pushDrawerBtn.addEventListener("click", () => {
    const opening = els.pushDrawer.classList.toggle("hidden") === false;
    if (opening) loadPushConfig();
  });

  els.closePushBtn.addEventListener("click", () => els.pushDrawer.classList.add("hidden"));

  els.previewPushBtn?.addEventListener("click", async () => {
    if (!els.pushPreviewBox) return;
    els.pushPreviewBox.classList.remove("hidden");
    els.pushPreviewBox.textContent = "Đang tạo bản xem trước tin nhắn...";
    const res = await sendMsg({ type: "PREVIEW_PUSH", days: state.days, mode: state.mode });
    if (!res.ok) {
      els.pushPreviewBox.textContent = `Không tải được xem trước: ${res.error}`;
      return;
    }
    const pv = res.data || {};
    const linksHtml = (pv.top_links || [])
      .map((l) => `<div>🔗 <a href="${esc(safeUrl(l.url))}" target="_blank" rel="noopener noreferrer">${esc(l.ticker)}: ${esc(l.title)}</a></div>`)
      .join("");
    els.pushPreviewBox.innerHTML = `<strong>${esc(pv.title || "")}</strong>\n${esc(pv.body || "")}${linksHtml ? `\n\n${linksHtml}` : ""}`;
  });

  els.savePushBtn.addEventListener("click", async () => {
    const payload = {
      ntfy_topic: els.ntfyTopicInput.value.trim(),
      auto_push_on_sync: els.autoPushCheck.checked,
    };
    if (els.tgTokenInput.value.trim()) payload.telegram_bot_token = els.tgTokenInput.value.trim();
    if (els.tgChatInput.value.trim()) payload.telegram_chat_id = els.tgChatInput.value.trim();
    const res = await sendMsg({ type: "SAVE_PUSH_CONFIG", payload });
    if (!res.ok) {
      showToast(`Không lưu được cấu hình: ${res.error}`, true);
      return;
    }
    els.tgTokenInput.value = "";
    await loadPushConfig();
    showToast("Đã lưu cấu hình đẩy thông báo điện thoại.");
  });

  els.sendMobileBtn.addEventListener("click", async () => {
    els.sendMobileBtn.disabled = true;
    const res = await sendMsg({ type: "PUSH_MOBILE", days: state.days, mode: state.mode, force: true });
    els.sendMobileBtn.disabled = false;
    if (!res.ok) {
      showToast(res.error || "Chưa cấu hình kênh đẩy điện thoại.", true);
      els.pushDrawer.classList.remove("hidden");
      loadPushConfig();
      return;
    }
    showToast(res.data?.message || "Đã gửi tóm tắt về điện thoại!");
  });
}

bindEvents();
loadDigest();
loadPushConfig();
