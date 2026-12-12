const pad = (value) => String(value).padStart(2, "0");
const between = (low, high) => (low + Math.random() * (high - low)).toFixed(2);

function stamp(date, secondsLater = 0) {
  return new Date(date.getTime() + secondsLater * 1000).toISOString().slice(0, 19).replace("T", " ");
}

function slashStamp(date) {
  const day = `${pad(date.getUTCDate())}/${pad(date.getUTCMonth() + 1)}/${date.getUTCFullYear()}`;
  return `${day} ${stamp(date).slice(11)}`;
}

/** Each preset turns a user and the current simulated time into raw log lines. */
export const PRESETS = [
  {
    label: "Ordinary purchase",
    lines: (user, now) => [
      `${stamp(now)} | user: ${user} | txn: purchase of £${between(20, 900)} from Leeds | device: iPhone 13`,
    ],
  },
  {
    label: "Huge amount",
    lines: (user, now) => [
      `${slashStamp(now)} ::: ${user} *** WITHDRAWAL ::: amt:${between(30000, 60000)}€ @ London <Pixel 6>`,
    ],
  },
  {
    label: "New place and device",
    lines: (user, now) => [
      `usr:${user}|transfer|$${between(100, 900)}|Oslo|${stamp(now)}|BlackBerry Bold`,
    ],
  },
  {
    label: "Rapid burst",
    lines: (user, now) =>
      Array.from(
        { length: 6 },
        (_, i) => `${stamp(now, i * 20)}::${user}::cashout::${between(100, 900)}::Cardiff::Pixel 6`,
      ),
  },
  { label: "Gibberish", lines: () => ["MALFORMED_LOG ??? 404"] },
];
