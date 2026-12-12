const DETECTORS = { rules: "rule", model: "model", "rules+model": "rule and model" };

/** Create an element. Text goes in as text, never as HTML, because logs are untrusted. */
export function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

export function formatMoney({ txn_amount, currency }) {
  return txn_amount.toLocaleString("en-GB", {
    style: "currency",
    currency,
    currencyDisplay: "narrowSymbol",
  });
}

/** Simulated timestamps have no timezone, so they are shown exactly as recorded. */
export function describeWhen(timestamp) {
  return new Date(`${timestamp}Z`).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
  });
}

function labelled(kind, text) {
  const node = element("span", { className: "badge", textContent: text });
  node.dataset.kind = kind;
  return node;
}

export function resultBadge({ is_anomaly, detected_by }) {
  return is_anomaly
    ? labelled("flagged", `Flagged by ${DETECTORS[detected_by]}`)
    : labelled("normal", "Normal");
}

export function rejectedBadge() {
  return labelled("unreadable", "Rejected");
}
