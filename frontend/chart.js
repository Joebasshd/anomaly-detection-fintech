import { describeWhen, element, formatMoney } from "./format.js";

const SVG = "http://www.w3.org/2000/svg";
const MARGIN = { top: 12, right: 12, bottom: 28, left: 52 };
const AMOUNT_TICKS = [10, 100, 1000, 10_000, 100_000];
const TICK_SPACING = 110;
const HOVER_RADIUS = 28;
const HOUR = 3_600_000;
const TIME_STEPS = [1, 2, 3, 6, 12, 24, 48, 96].map((hours) => hours * HOUR);

function svgElement(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function timeTicks(start, end, width) {
  const step =
    TIME_STEPS.find((size) => (end - start) / size <= width / TICK_SPACING) ?? TIME_STEPS.at(-1);
  const ticks = [];
  for (let tick = Math.ceil(start / step) * step; tick <= end; tick += step) ticks.push(tick);
  return ticks;
}

/** Scatter chart of amount (log scale, in pounds) against simulated time. */
export function createChart(container, tooltip) {
  let transactions = [];
  let points = [];
  let selectedId = null;
  let ring = null;

  function draw() {
    const { clientWidth: width, clientHeight: height } = container;
    if (!width || !transactions.length) return;
    const times = transactions.map(({ timestamp }) => Date.parse(`${timestamp}Z`));
    const start = Math.min(...times);
    const end = Math.max(...times, start + HOUR);
    const right = width - MARGIN.right;
    const bottom = height - MARGIN.bottom;
    const [lowest, highest] = [AMOUNT_TICKS[0], AMOUNT_TICKS.at(-1)].map(Math.log10);
    const x = (time) => MARGIN.left + ((time - start) / (end - start)) * (right - MARGIN.left);
    const y = (amount) => {
      const position = (Math.log10(Math.max(amount, 1)) - lowest) / (highest - lowest);
      return bottom - Math.min(Math.max(position, 0), 1) * (bottom - MARGIN.top);
    };

    const svg = svgElement("svg", { viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
    for (const amount of AMOUNT_TICKS) {
      const line = { x1: MARGIN.left, x2: right, y1: y(amount), y2: y(amount) };
      svg.append(svgElement("line", { class: amount === AMOUNT_TICKS[0] ? "axis" : "grid", ...line }));
      const label = amount >= 1000 ? `£${amount / 1000}K` : `£${amount}`;
      svg.append(
        svgElement("text", { x: MARGIN.left - 8, y: y(amount) + 4, "text-anchor": "end" }, label),
      );
    }
    for (const tick of timeTicks(start, end, right - MARGIN.left)) {
      const position = x(tick);
      if (position < MARGIN.left + 40 || position > right - 40) continue;
      const label = describeWhen(new Date(tick).toISOString().slice(0, 19));
      svg.append(svgElement("text", { x: position, y: height - 8, "text-anchor": "middle" }, label));
    }

    points = transactions
      .map((transaction, index) => ({
        transaction,
        x: x(times[index]),
        y: y(transaction.amount_gbp),
      }))
      .sort((a, b) => a.x - b.x);
    for (const flagged of [false, true]) {
      for (const point of points.filter(({ transaction }) => transaction.is_anomaly === flagged)) {
        svg.append(
          flagged
            ? svgElement("path", {
                class: "dot-flagged",
                d: `M${point.x} ${point.y - 7}l7 7-7 7-7-7z`,
              })
            : svgElement("circle", { class: "dot-normal", cx: point.x, cy: point.y, r: 4 }),
        );
      }
    }
    ring = svgElement("circle", { class: "focus-ring", r: 10, visibility: "hidden" });
    svg.append(ring);
    container.replaceChildren(svg);
    select(points.find(({ transaction }) => transaction.id === selectedId));
  }

  function select(point) {
    selectedId = point?.transaction.id ?? null;
    tooltip.hidden = !point;
    ring?.setAttribute("visibility", point ? "visible" : "hidden");
    if (!point) return;

    ring.setAttribute("cx", point.x);
    ring.setAttribute("cy", point.y);
    const { transaction } = point;
    tooltip.replaceChildren(
      element("strong", { textContent: formatMoney(transaction) }),
      element("span", { textContent: `${transaction.txn_type} by ${transaction.user_id}` }),
      element("span", {
        textContent: `${describeWhen(transaction.timestamp)}, location: ${transaction.location}`,
      }),
      element("span", { textContent: transaction.explanation ?? "Normal" }),
    );
    const left = container.offsetLeft + point.x;
    const edge = container.offsetLeft + container.clientWidth;
    const fitsRight = left + 16 + tooltip.offsetWidth < edge;
    tooltip.style.left = `${fitsRight ? left + 16 : Math.max(left - 16 - tooltip.offsetWidth, 8)}px`;
    tooltip.style.top = `${container.offsetTop + Math.max(point.y - 20, 0)}px`;
  }

  container.addEventListener("pointermove", (event) => {
    const box = container.getBoundingClientRect();
    const distance = (point) =>
      Math.hypot(point.x - (event.clientX - box.left), point.y - (event.clientY - box.top));
    const nearest = points.reduce(
      (best, point) => (!best || distance(point) < distance(best) ? point : best),
      null,
    );
    select(nearest && distance(nearest) <= HOVER_RADIUS ? nearest : null);
  });
  container.addEventListener("pointerleave", () => select(null));
  container.addEventListener("blur", () => select(null));
  container.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!step || !points.length) return;
    event.preventDefault();
    const current = points.findIndex(({ transaction }) => transaction.id === selectedId);
    const next = current === -1 ? points.length - 1 : current + step;
    select(points[Math.min(Math.max(next, 0), points.length - 1)]);
  });
  new ResizeObserver(draw).observe(container);

  return {
    update(latest) {
      transactions = latest;
      draw();
    },
  };
}
