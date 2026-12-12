import { createChart } from "./chart.js";
import { describeWhen, element, formatMoney, rejectedBadge, resultBadge } from "./format.js";
import { PRESETS } from "./presets.js";

const API_URL = (window.API_URL ?? "").replace(/\/+$/, "");
const POLL_MS = 3000;
const SLOW_START_MS = 4000;
const RETRY_MS = 5000;
const RESULT_TIMEOUT_MS = 30_000;
const MAX_LINES = 10;
// The shared feed can be a second or two old, so a fresh verdict outranks it briefly.
const VERDICT_PRIORITY_MS = 5000;

const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const count = (value) => value.toLocaleString("en-GB");

const chart = createChart($("chart"), $("tooltip"));
const alertItems = new Map();
const recentVerdicts = new Map();
let latestFeed = null;
let paused = false;

async function request(path, options = {}) {
  const response = await fetch(API_URL + path, {
    ...options,
    headers: options.body ? { "Content-Type": "application/json" } : {},
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : "The server refused that request");
  }
  return body;
}

function describeError(error) {
  return error instanceof TypeError
    ? "Could not reach the server. Please try again."
    : error.message;
}

function showActionError(error) {
  $("action-error").hidden = !error;
  $("action-error").textContent = error ? describeError(error) : "";
}

function setConnection(state, label) {
  if ($("connection").textContent === label) return;
  $("connection").dataset.state = state;
  $("connection").textContent = label;
}

function showWaiting() {
  setConnection("connecting", "Waking up the server, which can take a minute or two");
}

function renderStats({ stats, simulator }) {
  const planted = Object.values(stats.planted_anomalies);
  const total = (key) => planted.reduce((sum, scenario) => sum + scenario[key], 0);
  const share = stats.transactions_scored ? stats.anomalies_flagged / stats.transactions_scored : 0;
  const latency = stats.average_latency_ms;

  $("scored").textContent = count(stats.transactions_scored);
  $("rejected").textContent = `${count(stats.logs_by_status.rejected ?? 0)} unreadable logs rejected`;
  $("flagged").textContent = count(stats.anomalies_flagged);
  $("flagged-share").textContent = `${(share * 100).toFixed(1)}% of transactions`;
  $("caught").textContent = `${count(total("caught"))} of ${count(total("planted"))}`;
  $("false-alarms").textContent =
    `${count(stats.false_alarms)} false ${stats.false_alarms === 1 ? "alarm" : "alarms"}`;
  $("latency").textContent = latency === null ? "–" : `${Math.round(latency)} ms`;
  if (simulator.running) {
    setConnection("live", `Live, ${simulator.logs_per_second} logs a second`);
  } else {
    setConnection("paused", "Simulator stopped");
  }
}

function renderModel({ model, stats }) {
  const reviewed = Object.values(stats.reviews).reduce((sum, value) => sum + value, 0);
  const trainedAt = new Date(`${model.trained_at}Z`).toLocaleTimeString("en-GB", {
    hour: "2-digit",
    minute: "2-digit",
  });
  $("model-status").textContent = model.retraining
    ? "Retraining now. The current model keeps scoring until the new one is ready."
    : `${count(reviewed)} reviewed. Model trained at ${trainedAt} on ${count(model.trained_on)} transactions.`;
  $("retrain").disabled = model.retraining;
}

function verdictOf(transaction) {
  const recent = recentVerdicts.get(transaction.id);
  const isFresh = recent && Date.now() - recent.at < VERDICT_PRIORITY_MS;
  return isFresh ? recent.verdict : transaction.verdict;
}

function createReviewControls(initial) {
  let transaction = initial;
  const buttons = {
    fraud: element("button", { type: "button", textContent: "Fraud" }),
    legitimate: element("button", { type: "button", textContent: "False alarm" }),
  };

  function refresh(updated) {
    transaction = updated;
    for (const [verdict, button] of Object.entries(buttons)) {
      button.setAttribute("aria-pressed", String(verdictOf(transaction) === verdict));
    }
  }

  async function review(verdict) {
    const next = verdictOf(transaction) === verdict ? null : verdict;
    try {
      await request(`/transactions/${transaction.id}/review`, {
        method: "PUT",
        body: JSON.stringify({ verdict: next }),
      });
      recentVerdicts.set(transaction.id, { verdict: next, at: Date.now() });
      transaction.verdict = next;
      showActionError(null);
    } catch (error) {
      showActionError(error);
    }
    refresh(transaction);
  }

  for (const [verdict, button] of Object.entries(buttons)) {
    button.addEventListener("click", () => review(verdict));
  }
  refresh(transaction);
  const controls = element("div", { className: "review" }, ...Object.values(buttons));
  return { controls, refresh };
}

function createAlert(transaction) {
  const { controls, refresh } = createReviewControls(transaction);
  const heading = element(
    "div",
    { className: "alert-heading" },
    `${formatMoney(transaction)} ${transaction.txn_type} by ${transaction.user_id}`,
    element("span", { textContent: describeWhen(transaction.timestamp) }),
  );
  const explanation = element("p", { textContent: transaction.explanation });
  return { item: element("li", {}, heading, explanation, controls), refresh };
}

// Items are reused between refreshes so that buttons keep keyboard focus.
function renderAlerts(alerts) {
  const currentIds = new Set(alerts.map(({ id }) => id));
  for (const [id, { item }] of alertItems) {
    if (currentIds.has(id)) continue;
    item.remove();
    alertItems.delete(id);
    recentVerdicts.delete(id);
  }
  for (const transaction of [...alerts].reverse()) {
    const existing = alertItems.get(transaction.id);
    if (existing) {
      existing.refresh(transaction);
    } else {
      const created = createAlert(transaction);
      alertItems.set(transaction.id, created);
      $("alerts").prepend(created.item);
    }
  }
  $("no-alerts").hidden = alerts.length > 0;
}

function renderLogs(transactions) {
  const cell = (textContent, className = "") => element("td", { textContent, className });
  $("logs").replaceChildren(
    ...transactions.map((transaction) =>
      element(
        "tr",
        {},
        element("td", { textContent: transaction.raw_text, title: transaction.raw_text }),
        cell(transaction.user_id),
        cell(transaction.txn_type),
        cell(formatMoney(transaction), "number"),
        cell(transaction.location),
        cell(transaction.device),
        element("td", {}, resultBadge(transaction)),
      ),
    ),
  );
}

async function refreshFeed() {
  const feed = await request("/feed");
  if (paused) return;
  const isFirst = latestFeed === null;
  latestFeed = feed;
  renderStats(feed);
  renderModel(feed);
  renderAlerts(feed.alerts);
  renderLogs(feed.transactions);
  chart.update(feed.transactions);
  if (isFirst && !$("raw-logs").value) fillPreset(PRESETS[0]);
}

async function poll() {
  while (true) {
    let delay = POLL_MS;
    if (!paused && !document.hidden) {
      try {
        await refreshFeed();
      } catch {
        delay = RETRY_MS;
        showWaiting();
      }
    }
    await wait(delay);
  }
}

function fillPreset(preset) {
  const recent = latestFeed?.transactions ?? [];
  const someone = recent[Math.floor(Math.random() * recent.length)];
  const now = recent.length ? new Date(`${recent[0].timestamp}Z`) : new Date();
  $("raw-logs").value = preset.lines(someone?.user_id ?? "user1001", now).join("\n");
}

async function waitForResult(id) {
  const deadline = Date.now() + RESULT_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const log = await request(`/logs/${id}`);
    if (log.status !== "pending") return log;
    await wait(250);
  }
  throw new Error("The queue is busy, so this is taking a while. It will still be processed.");
}

function renderResult({ transaction, error }) {
  if (!transaction) {
    return element(
      "div",
      { className: "result" },
      rejectedBadge(),
      element("p", { textContent: error }),
    );
  }
  const fields = {
    User: transaction.user_id,
    Type: transaction.txn_type,
    Amount: formatMoney(transaction),
    Location: transaction.location,
    Device: transaction.device,
  };
  const details = Object.entries(fields).flatMap(([name, value]) => [
    element("dt", { textContent: name }),
    element("dd", { textContent: value }),
  ]);
  const explanation = transaction.explanation ?? "Nothing unusual for this user.";
  return element(
    "div",
    { className: "result" },
    resultBadge(transaction),
    element("dl", {}, ...details),
    element("p", { textContent: explanation }),
  );
}

async function submitLines(lines) {
  // Sent one after another because the order decides which one is the fifth in an hour.
  const ids = [];
  for (const line of lines) {
    const log = await request("/logs", { method: "POST", body: JSON.stringify({ raw_log: line }) });
    ids.push(log.id);
  }
  return Promise.all(ids.map(waitForResult));
}

$("try-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  const message = (textContent, className = "") =>
    $("try-results").replaceChildren(element("p", { textContent, className }));
  const lines = $("raw-logs")
    .value.split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return message("Enter at least one line.", "error");
  if (lines.length > MAX_LINES) return message(`Send at most ${MAX_LINES} lines at a time.`, "error");

  button.disabled = true;
  message("Waiting for a result…");
  try {
    $("try-results").replaceChildren(...(await submitLines(lines)).map(renderResult));
  } catch (error) {
    message(describeError(error), "error");
  } finally {
    button.disabled = false;
  }
});

$("pause").addEventListener("click", () => {
  paused = !paused;
  $("pause").setAttribute("aria-pressed", String(paused));
  $("pause").textContent = paused ? "Resume view" : "Pause view";
  if (paused) setConnection("paused", "View paused");
  else refreshFeed().catch(() => {});
});

$("retrain").addEventListener("click", async () => {
  $("retrain").disabled = true;
  try {
    const model = await request("/model/retrain", { method: "POST" });
    showActionError(null);
    renderModel({ model, stats: latestFeed.stats });
  } catch (error) {
    showActionError(error);
    $("retrain").disabled = false;
  }
});

for (const preset of PRESETS) {
  const button = element("button", { type: "button", textContent: preset.label });
  button.addEventListener("click", () => fillPreset(preset));
  $("presets").append(button);
}

// Free hosts hold the first request open while the server wakes, so it never fails.
setTimeout(() => {
  if (!latestFeed) showWaiting();
}, SLOW_START_MS);
poll();
