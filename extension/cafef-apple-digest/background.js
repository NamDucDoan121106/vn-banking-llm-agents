const DEFAULT_API_BASE = "http://127.0.0.1:8501";
const ALARM_NAME = "cafef-ai-digest-poll";
const POLL_MINUTES = 15;

async function getSettings() {
  const data = await chrome.storage.local.get([
    "apiBase",
    "lastDigestId",
    "lastDigest",
    "desktopNotify",
  ]);
  return {
    apiBase: (data.apiBase || DEFAULT_API_BASE).replace(/\/+$/, ""),
    lastDigestId: data.lastDigestId || "",
    lastDigest: data.lastDigest || null,
    desktopNotify: data.desktopNotify !== false,
  };
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  const text = await res.text();
  let json = {};
  try {
    json = text ? JSON.parse(text) : {};
  } catch {
    json = { error: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    throw new Error(json.error || json.message || `HTTP ${res.status}`);
  }
  return json;
}

function updateBadge(digest) {
  const highCnt = Number(digest?.high_priority_count || 0);
  const totalCnt = Number(digest?.total_notifications || 0);
  if (highCnt > 0) {
    chrome.action.setBadgeText({ text: String(highCnt > 99 ? "99+" : highCnt) });
    chrome.action.setBadgeBackgroundColor({ color: "#e11d48" });
  } else if (totalCnt > 0) {
    chrome.action.setBadgeText({ text: String(totalCnt > 99 ? "99+" : totalCnt) });
    chrome.action.setBadgeBackgroundColor({ color: "#0284c7" });
  } else {
    chrome.action.setBadgeText({ text: "" });
  }
}

async function pollDigest({ notifyIfNew = true, days = 3, mode = "auto", ticker = "ALL" } = {}) {
  const settings = await getSettings();
  const url = `${settings.apiBase}/api/digest?days=${encodeURIComponent(days)}&mode=${encodeURIComponent(mode)}&ticker=${encodeURIComponent(ticker)}`;
  const digest = await fetchJson(url);
  updateBadge(digest);

  const isNew = Boolean(digest.digest_id && digest.digest_id !== settings.lastDigestId);
  await chrome.storage.local.set({
    lastDigestId: digest.digest_id || "",
    lastDigest: digest,
    lastFetchedAt: new Date().toISOString(),
  });

  if (notifyIfNew && isNew && settings.desktopNotify && (digest.stacks || []).length > 0) {
    const top = digest.stacks[0];
    chrome.notifications.create(`digest-${digest.digest_id}`, {
      type: "basic",
      iconUrl: "icons/icon128.png",
      title: `CafeF AI Digest · ${digest.total_notifications || 0} tin`,
      message: `${top.ticker}: ${top.apple_summary_title}\n${top.proposal_line}`,
      priority: top.priority === "HIGH" ? 2 : 1,
    });
  }
  return digest;
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.alarms.create(ALARM_NAME, { periodInMinutes: POLL_MINUTES, delayInMinutes: 0.1 });
  pollDigest({ notifyIfNew: false }).catch(() => {});
});

chrome.runtime.onStartup.addListener(() => {
  chrome.alarms.create(ALARM_NAME, { periodInMinutes: POLL_MINUTES, delayInMinutes: 0.2 });
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === ALARM_NAME) {
    pollDigest({ notifyIfNew: true }).catch(() => {});
  }
});

chrome.notifications.onClicked.addListener(async () => {
  const settings = await getSettings();
  chrome.tabs.create({ url: `${settings.apiBase}/` });
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    const settings = await getSettings();
    const apiBase = settings.apiBase;

    if (msg?.type === "FETCH_DIGEST") {
      const digest = await pollDigest({
        notifyIfNew: false,
        days: Number(msg.days || 3),
        mode: msg.mode || "auto",
        ticker: msg.ticker || "ALL",
      });
      return { ok: true, data: digest, apiBase };
    }

    if (msg?.type === "ANALYZE_PAGE") {
      const data = await fetchJson(`${apiBase}/api/extension/analyze-page`, {
        method: "POST",
        body: JSON.stringify({
          title: msg.title || "",
          snippet: msg.snippet || "",
          url: msg.url || "",
          mode: msg.mode || "auto",
        }),
      });
      return { ok: true, data, apiBase };
    }

    if (msg?.type === "SYNC_NOW") {
      const syncRes = await fetchJson(`${apiBase}/api/sync`, {
        method: "POST",
        body: JSON.stringify({ mode: "online_hedge", max_new_news: 15 }),
      });
      const digest = await pollDigest({ notifyIfNew: false, days: Number(msg.days || 3), mode: msg.mode || "auto" });
      return { ok: true, data: { sync: syncRes, digest }, apiBase };
    }

    if (msg?.type === "GET_PUSH_CONFIG") {
      const data = await fetchJson(`${apiBase}/api/push/config`);
      return { ok: true, data, apiBase };
    }

    if (msg?.type === "PREVIEW_PUSH") {
      const url = `${apiBase}/api/push/preview?days=${encodeURIComponent(Number(msg.days || 3))}&mode=${encodeURIComponent(msg.mode || "auto")}`;
      const data = await fetchJson(url);
      return { ok: true, data, apiBase };
    }

    if (msg?.type === "SAVE_PUSH_CONFIG") {
      const data = await fetchJson(`${apiBase}/api/push/config`, {
        method: "POST",
        body: JSON.stringify(msg.payload || {}),
      });
      return { ok: true, data, apiBase };
    }

    if (msg?.type === "PUSH_MOBILE") {
      const data = await fetchJson(`${apiBase}/api/push/send`, {
        method: "POST",
        body: JSON.stringify({
          days: Number(msg.days || 3),
          mode: msg.mode || "auto",
          force: msg.force !== false,
        }),
      });
      return { ok: true, data, apiBase };
    }

    if (msg?.type === "OPEN_DASHBOARD") {
      chrome.tabs.create({ url: `${apiBase}/` });
      return { ok: true };
    }

    return { ok: false, error: `Unknown message type: ${msg?.type}` };
  })()
    .then((res) => sendResponse(res))
    .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
  return true;
});
