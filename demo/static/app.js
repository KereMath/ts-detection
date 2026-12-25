"use strict";
/* Page of the ts-detection demo. Everything that comes from the user or the server is written with textContent. */

const NAMES = {
  point_anomaly: "Point anomaly", collective_anomaly: "Collective anomaly", mean_shift: "Mean shift",
  variance_shift: "Variance shift", trend_shift: "Trend shift", contextual_anomaly: "Contextual anomaly",
  stationary: "Stationary", deterministic_trend: "Deterministic trend", stochastic_trend: "Stochastic trend",
  volatility: "Volatility",
};
/* The colour of an event type follows the type, in this fixed order. */
const ORDER = ["point_anomaly", "collective_anomaly", "mean_shift", "variance_shift", "trend_shift", "contextual_anomaly"];
const SVG = "http://www.w3.org/2000/svg";
const state = { info: { min_points: 50, max_points: 10000, examples: [] }, values: [], result: null, table: null, hover: null };

const $ = (id) => document.getElementById(id);
function html(tag, className, text, parent) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}
function svg(tag, attributes, parent) {
  const node = document.createElementNS(SVG, tag);
  for (const key in attributes) node.setAttribute(key, attributes[key]);
  if (parent) parent.appendChild(node);
  return node;
}
const whole = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
function number(value, digits) {
  if (!Number.isFinite(value)) return "–";
  const size = Math.abs(value);
  if (size !== 0 && (size >= 1e6 || size < 1e-3)) return value.toExponential(2).replace("-", "−");
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: digits === undefined ? 3 : digits }).format(value).replace("-", "−");
}
function plural(count, word) { return count + " " + (count === 1 ? word : word.endsWith("y") ? word.slice(0, -1) + "ies" : word + "s"); }
function listed(parts) { return parts.length < 2 ? parts.join("") : parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1]; }

/* ---------- input ---------- */

/* Text -> numbers. A decimal comma is assumed when there is no point anywhere and every entry looks like 1,5. */
function parseNumbers(text) {
  let source = text.trim();
  if (!source) return { values: [], bad: [], decimalComma: false };
  const entries = source.split(/[\s;]+/).filter(Boolean);
  const decimalComma = !source.includes(".") && /\d,\d/.test(source) && entries.length > 1 &&
    entries.every((entry) => /^[-+]?\d+(,\d+)?([eE][-+]?\d+)?$/.test(entry));
  if (decimalComma) source = source.replace(/,/g, ".");
  const values = [], bad = [];
  for (const token of source.split(/[\s,;]+/).filter(Boolean)) {
    const value = Number(token);
    if (Number.isFinite(value)) values.push(value); else bad.push(token);
  }
  return { values, bad, decimalComma };
}

/* A file with a header row -> its numeric columns. Returns null when the file is a plain list of numbers. */
function parseTable(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim());
  if (lines.length < 2 || !/[A-Za-z_]/.test(lines[0])) return null;
  const delimiter = ["\t", ";", ","].find((mark) => lines[0].includes(mark));
  const split = (line) => (delimiter ? line.split(delimiter) : [line]).map((cell) => cell.trim().replace(/^"|"$/g, ""));
  const header = split(lines[0]);
  const rows = lines.slice(1).map(split);
  const toNumber = (cell) => Number(delimiter === "," ? cell : cell.replace(",", "."));
  const columns = [];
  header.forEach((name, j) => {
    const cells = rows.map((row) => row[j]).filter((cell) => cell !== undefined && cell !== "");
    const numbers = cells.map(toNumber).filter(Number.isFinite);
    if (cells.length && numbers.length >= 0.9 * cells.length) columns.push({ name: name || "column " + (j + 1), values: numbers });
  });
  return columns.length ? columns : null;
}

function current() {
  const parsed = parseNumbers($("values").value);
  const { min_points: low, max_points: high } = state.info;
  let problem = null;
  if (parsed.bad.length) problem = plural(parsed.bad.length, "entry") + " not a number, for example “" + parsed.bad[0].slice(0, 20) + "”.";
  else if (parsed.values.length < low || parsed.values.length > high)
    problem = "The series has " + whole.format(parsed.values.length) + " values; this page accepts " + low + " to " + whole.format(high) + ".";
  return { values: parsed.values, problem, decimalComma: parsed.decimalComma, bad: parsed.bad };
}

function showCount() {
  const { values, decimalComma, bad } = current();
  let text = "No values yet.";
  if (values.length) {
    let low = Infinity, high = -Infinity;
    for (const value of values) { if (value < low) low = value; if (value > high) high = value; }
    text = whole.format(values.length) + " values, from " + number(low) + " to " + number(high) + ".";
    if (decimalComma) text += " Commas were read as decimal commas.";
  }
  if (bad.length) text += " " + plural(bad.length, "entry") + " not a number.";
  $("count").textContent = text;
}

function setValues(values) {
  $("values").value = values.join("\n");
  showCount();
}

function setStatus(text, isError) {
  const node = $("status");
  node.textContent = text || "";
  node.className = "status" + (isError ? " error" : "");
}

function truthText(example) {
  const truth = example.truth;
  const parts = [NAMES[truth.base] || truth.base];
  parts.push(truth.events.length ? truth.events.map((name) => (NAMES[name] || name).toLowerCase()).join(", ") : "no events");
  if (truth.seasonal_periods.length) parts.push("seasonal period " + truth.seasonal_periods.join(", "));
  return "Example " + (example.id + 1) + " · " + whole.format(example.length) + " points · " + parts.join(" · ");
}

async function loadExample(id) {
  setStatus("Loading the example…");
  try {
    const response = await fetch("api/examples/" + encodeURIComponent(id));
    if (!response.ok) throw new Error("The example could not be loaded.");
    const body = await response.json();
    $("column-field").hidden = true;
    setValues(body.values);
    await run();
  } catch (error) { setStatus(error.message, true); }
}

function readFile(file) {
  if (!file) return;
  if (file.size > 5_000_000) { setStatus("The file is larger than 5 MB.", true); return; }
  const reader = new FileReader();
  reader.onload = () => {
    const columns = parseTable(String(reader.result));
    const field = $("column-field"), select = $("column");
    select.textContent = "";
    state.table = columns;
    if (columns && columns.length) {
      columns.forEach((column, j) => { const option = html("option", null, column.name, select); option.value = String(j); });
      select.value = String(columns.length - 1);
      field.hidden = columns.length < 2;
      setValues(columns[columns.length - 1].values);
    } else {
      field.hidden = true;
      $("values").value = String(reader.result);
      showCount();
    }
    $("example").value = "";
    setStatus("");
  };
  reader.onerror = () => setStatus("The file could not be read.", true);
  reader.readAsText(file);
}

/* ---------- request ---------- */

async function run() {
  const { values, problem } = current();
  if (problem) { setStatus(problem, true); return; }
  const button = $("run");
  button.disabled = true;
  $("result").classList.add("stale");
  setStatus(values.length > 2000 ? "Analysing… a long series can take up to half a minute." : "Analysing…");
  try {
    const response = await fetch("api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        values, deseasonalize: $("deseasonalize").checked, gate: $("gate").value,
        events: $("events").value, contextual: $("contextual").checked,
      }),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The request failed (" + response.status + ").");
    state.values = values;
    state.result = body;
    state.hover = null;
    $("adjusted").checked = false;
    render();
    setStatus("Done in " + number(body.seconds, 1) + " s.");
  } catch (error) {
    setStatus(error.message || "The request failed.", true);
  } finally {
    button.disabled = false;
    $("result").classList.remove("stale");
  }
}

/* ---------- result ---------- */

function render() {
  const r = state.result;
  $("result").hidden = false;

  $("decision").textContent = r.stationary ? "Stationary" : "Not stationary";
  let reason;
  if (r.gate_fired) reason = "The stationarity gate scored " + number(r.gate_score, 2) + ", at or above its threshold of " + number(r.gate_threshold, 2) + ".";
  else if (r.stationary) reason = "Stationary base type, no event and no seasonal period.";
  else {
    const because = [];
    if (r.base !== "stationary") because.push("the base type is " + NAMES[r.base].toLowerCase());
    if (r.events.length) because.push(plural(r.events.length, "event") + (r.events.length === 1 ? " was" : " were") + " found");
    if (r.seasonal_periods.length) because.push("a seasonal period was found");
    reason = "Because " + listed(because) + ".";
  }
  $("decision-note").textContent = reason;

  $("base").textContent = NAMES[r.base] || r.base;
  const bars = $("base-bars");
  bars.textContent = "";
  const best = Object.keys(r.base_probabilities).reduce((a, b) => (r.base_probabilities[a] >= r.base_probabilities[b] ? a : b));
  for (const name of Object.keys(r.base_probabilities)) {
    const p = r.base_probabilities[name];
    const row = html("div", "bar-row" + (name === best ? " top-row" : ""), null, bars);
    html("span", null, NAMES[name] || name, row);
    const track = html("div", "bar-track", null, row);
    html("div", "bar-fill", null, track).style.width = (100 * p).toFixed(1) + "%";
    html("span", "bar-value", p.toFixed(2), row);
  }

  const counts = {};
  for (const event of r.events) counts[event.type] = (counts[event.type] || 0) + 1;
  $("event-count").textContent = String(r.events.length);
  $("event-note").textContent = r.events.length
    ? ORDER.filter((name) => counts[name]).map((name) => plural(counts[name], NAMES[name].toLowerCase())).join(", ")
    : (r.gate_fired ? "The gate answered; events are not reported." : "No event was found.");

  const stepOn = $("deseasonalize").checked;
  $("periods").textContent = r.seasonal_periods.length ? r.seasonal_periods.join(", ") : (stepOn ? "None" : "Not checked");
  $("periods-note").textContent = r.seasonal_periods.length
    ? "Removed before the networks read the series."
    : (stepOn ? "The seasonality step found no period." : "The seasonality step is switched off.");

  $("gate-score").textContent = r.gate_score === null ? "–" : r.gate_score.toFixed(2);
  $("gate-note").textContent = r.gate_threshold === null
    ? "The gate is switched off."
    : "Threshold " + number(r.gate_threshold, 2) + (r.gate_fired ? ": stationary, no events." : ": below it, the networks decide.");

  $("adjusted-field").hidden = !r.adjusted;
  const source = r.event_source === "cnn_bilstm" ? "the CNN–BiLSTM models" : "the segmentation network";
  $("chart-sub").textContent = whole.format(r.length) + " points. Shaded spans are the detected events; the rows below show the score of each event type from " + source + ".";
  $("chart").setAttribute("aria-label", "Line chart of the series with " + plural(r.events.length, "detected event") + ". The events are listed in the table below.");

  const body = $("events-table").querySelector("tbody");
  body.textContent = "";
  for (const event of r.events) {
    const row = html("tr", null, null, body);
    const cell = html("td", null, null, row);
    const label = html("span", "type-cell c-" + event.type, null, cell);
    html("i", null, null, label);
    html("span", null, NAMES[event.type] || event.type, label);
    html("td", "num", whole.format(event.start), row);
    html("td", "num", whole.format(event.end), row);
    html("td", "num", whole.format(event.location), row);
    html("td", "num", event.score.toFixed(3), row);
  }
  $("table-note").textContent = r.events.length
    ? "Time steps count from 0. Start and end bound the event; the end is not part of it."
    : "No events to list.";
  draw();
}

/* ---------- chart ---------- */

function niceStep(span, target) {
  const raw = span / Math.max(1, target), power = Math.pow(10, Math.floor(Math.log10(raw)));
  const unit = raw / power;
  return (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10) * power;
}
function ticks(low, high, target) {
  const step = niceStep(high - low || 1, target), out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { values: out, step };
}
function tickLabel(value, step) {
  const size = Math.max(Math.abs(value), step);
  if (size >= 10000) return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(value).replace("-", "−");
  if (step < 1e-3 && value !== 0) return value.toExponential(1).replace("-", "−");
  const digits = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace("-", "−");
}
/* Points to draw for a long series: the lowest and the highest value of every pixel column, in time order. */
function thin(values, width) {
  const n = values.length;
  if (n <= 2 * width) return values.map((value, i) => [i, value]);
  const out = [], per = n / width;
  for (let column = 0; column < width; column++) {
    const from = Math.floor(column * per), to = Math.min(n, Math.floor((column + 1) * per));
    if (to <= from) continue;
    let lo = from, hi = from;
    for (let i = from + 1; i < to; i++) { if (values[i] < values[lo]) lo = i; if (values[i] > values[hi]) hi = i; }
    if (lo === hi) out.push([lo, values[lo]]);
    else if (lo < hi) out.push([lo, values[lo]], [hi, values[hi]]);
    else out.push([hi, values[hi]], [lo, values[lo]]);
  }
  return out;
}

let view = null;     // geometry of the drawn chart, for the hover layer

function draw() {
  const box = $("chart");
  const r = state.result;
  box.textContent = "";
  view = null;
  if (!r) return;
  const series = $("adjusted").checked && r.adjusted ? r.adjusted : state.values;
  const n = series.length;
  const lanes = ORDER.filter((name) => r.probabilities[name]);
  const width = Math.max(320, Math.floor(box.clientWidth));
  const margin = { left: 54, right: 12, top: 24, bottom: 26 };
  const mainHeight = 230, laneHeight = 46, laneGap = 10, gap = 18;
  const plotWidth = width - margin.left - margin.right;
  const lanesTop = margin.top + mainHeight + gap;
  const bottom = lanesTop + lanes.length * (laneHeight + laneGap) - laneGap;
  const height = bottom + margin.bottom;
  const x = (i) => margin.left + (n > 1 ? (i * plotWidth) / (n - 1) : plotWidth / 2);
  const half = n > 1 ? plotWidth / (n - 1) / 2 : 0;

  let low = Infinity, high = -Infinity;
  for (const value of series) { if (value < low) low = value; if (value > high) high = value; }
  const pad = (high - low || Math.abs(high) || 1) * 0.06;
  low -= pad; high += pad;
  const y = (value) => margin.top + mainHeight - ((value - low) / (high - low)) * mainHeight;

  const root = svg("svg", { viewBox: "0 0 " + width + " " + height, width, height, "aria-hidden": "true" }, box);

  /* grid and axes of the series */
  const yTicks = ticks(low, high, 4);
  for (const value of yTicks.values) {
    svg("line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: y(value), y2: y(value) }, root);
    svg("text", { class: "tick", x: margin.left - 8, y: y(value) + 4, "text-anchor": "end" }, root).textContent = tickLabel(value, yTicks.step);
  }
  const xTicks = ticks(0, n - 1, Math.max(3, Math.floor(plotWidth / 110)));
  for (const value of xTicks.values) {
    if (value !== Math.round(value)) continue;
    svg("line", { class: "axis", x1: x(value), x2: x(value), y1: bottom, y2: bottom + 4 }, root);
    svg("text", { class: "tick", x: x(value), y: bottom + 17, "text-anchor": "middle" }, root).textContent = whole.format(value);
  }
  svg("text", { class: "tick", x: width - margin.right, y: height - 1, "text-anchor": "end" }, root).textContent = "time step";

  /* detected events: a span over the series, a solid marker at its top, a dot on a point anomaly */
  const spans = r.events.map((event) => {
    let left = x(event.start) - half, right = x(event.end - 1) + half;
    if (right - left < 4) { const middle = (left + right) / 2; left = middle - 2; right = middle + 2; }
    left = Math.max(margin.left, left); right = Math.min(width - margin.right, right);
    return { event, left, right };
  });
  for (const span of spans) {
    const group = svg("g", { class: "c-" + span.event.type }, root);
    svg("rect", { class: "band", x: span.left, y: margin.top, width: span.right - span.left, height: mainHeight }, group);
    const pill = Math.max(6, span.right - span.left), center = (span.left + span.right) / 2;
    svg("rect", { class: "pill", x: Math.max(margin.left, Math.min(width - margin.right - pill, center - pill / 2)), y: margin.top - 2, width: pill, height: 4, rx: 2 }, group);
  }
  if (spans.length && spans.length <= 4) {
    let edge = -Infinity;
    for (const span of spans) {
      const label = NAMES[span.event.type] || span.event.type, size = label.length * 6.1;
      const center = Math.max(margin.left + size / 2, Math.min(width - margin.right - size / 2, (span.left + span.right) / 2));
      if (center - size / 2 < edge + 10) continue;
      svg("text", { class: "name", x: center, y: margin.top - 9, "text-anchor": "middle" }, root).textContent = label;
      edge = center + size / 2;
    }
  }

  const line = thin(series, plotWidth).map(([i, value]) => x(i).toFixed(1) + "," + y(value).toFixed(1)).join("L");
  svg("path", { class: n > 2 * plotWidth ? "series dense" : "series", d: "M" + line }, root);
  for (const span of spans) {
    if (span.event.type !== "point_anomaly") continue;
    const at = Math.min(n - 1, Math.max(0, span.event.location));
    svg("circle", { class: "dot c-point_anomaly", cx: x(at), cy: y(series[at]), r: 4 }, root);
  }

  /* one row per event type: its score at every time step and the threshold of the decision */
  lanes.forEach((name, k) => {
    const top = lanesTop + k * (laneHeight + laneGap), base = top + laneHeight;
    const p = r.probabilities[name], scale = (value) => base - value * (laneHeight - 14);
    const group = svg("g", { class: "c-" + name }, root);
    svg("line", { class: "axis", x1: margin.left, x2: width - margin.right, y1: base, y2: base }, group);
    const points = thin(p, plotWidth).map(([i, value]) => x(i).toFixed(1) + "," + scale(value).toFixed(1));
    svg("path", { class: "wash", d: "M" + x(0).toFixed(1) + "," + base + "L" + points.join("L") + "L" + x(n - 1).toFixed(1) + "," + base + "Z" }, group);
    svg("path", { class: "trace", d: "M" + points.join("L") }, group);
    svg("rect", { class: "swatch", x: margin.left, y: top + 1, width: 8, height: 8, rx: 2 }, group);
    svg("text", { class: "name", x: margin.left + 13, y: top + 9 }, group).textContent = NAMES[name] || name;
    svg("text", { class: "tick", x: margin.left - 8, y: base + 3, "text-anchor": "end" }, group).textContent = "0";
    svg("text", { class: "tick", x: margin.left - 8, y: scale(1) + 4, "text-anchor": "end" }, group).textContent = "1";
    const threshold = r.thresholds[name];
    if (threshold !== null && threshold !== undefined) {
      svg("line", { class: "threshold", x1: margin.left, x2: width - margin.right, y1: scale(threshold), y2: scale(threshold) }, group);
      svg("text", { class: "tick", x: width - margin.right, y: top + 9, "text-anchor": "end" }, group).textContent = "threshold " + number(threshold, 2);
    }
  });

  /* hover layer */
  const cross = svg("line", { class: "cross", y1: margin.top, y2: bottom, visibility: "hidden" }, root);
  const cursor = svg("circle", { class: "cursor", r: 4, visibility: "hidden" }, root);
  const hit = svg("rect", { class: "hit", x: margin.left - half, y: margin.top, width: plotWidth + 2 * half, height: bottom - margin.top }, root);
  const tip = html("div", "tooltip", null, box);
  tip.hidden = true;
  view = { n, x, y, series, lanes, width, margin, plotWidth, cross, cursor, tip, root };
  hit.addEventListener("pointermove", (event) => {
    const frame = root.getBoundingClientRect();
    const position = ((event.clientX - frame.left) / frame.width) * width;
    point(Math.round(((position - margin.left) / plotWidth) * (n - 1)));
  });
  hit.addEventListener("pointerleave", () => { if (document.activeElement !== box) point(null); });
  if (state.hover !== null) point(state.hover);
}

/* Show the crosshair and the readout at time step i; null hides them. */
function point(i) {
  if (!view) return;
  const { n, x, y, series, lanes, width, cross, cursor, tip, root } = view;
  const r = state.result;
  if (i === null || !Number.isFinite(i)) {
    state.hover = null;
    cross.setAttribute("visibility", "hidden"); cursor.setAttribute("visibility", "hidden"); tip.hidden = true;
    return;
  }
  i = Math.max(0, Math.min(n - 1, i));
  state.hover = i;
  cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
  cursor.setAttribute("cx", x(i)); cursor.setAttribute("cy", y(series[i])); cursor.setAttribute("visibility", "visible");

  tip.textContent = "";
  html("div", "tip-head", "Time step " + whole.format(i), tip);
  const value = html("div", "tip-row", null, tip);
  html("i", "key", null, value);
  html("strong", null, number(series[i], 4), value);
  html("span", null, "value", value);
  for (const name of lanes) {
    const inside = r.events.find((event) => event.type === name && event.start <= i && i < event.end);
    const row = html("div", "tip-row c-" + name + (inside ? " inside" : ""), null, tip);
    html("i", "key", null, row);
    html("strong", null, r.probabilities[name][i].toFixed(2), row);
    html("span", null, (NAMES[name] || name) + (inside ? " · event " + whole.format(inside.start) + "–" + whole.format(inside.end - 1) : ""), row);
  }
  tip.hidden = false;
  const frame = root.getBoundingClientRect(), scale = frame.width / width;
  const left = x(i) * scale, room = frame.width - left;
  tip.style.top = "8px";
  if (room > tip.offsetWidth + 24) { tip.style.left = left + 14 + "px"; tip.style.right = "auto"; }
  else { tip.style.left = "auto"; tip.style.right = room + 14 + "px"; }
}

/* ---------- wiring ---------- */

function download() {
  if (!state.result) return;
  const blob = new Blob([JSON.stringify({ values: state.values, result: state.result })], { type: "application/json" });
  const link = html("a", null, null, document.body);
  link.href = URL.createObjectURL(blob);
  link.download = "ts-detection-result.json";
  link.click();
  setTimeout(() => { URL.revokeObjectURL(link.href); link.remove(); }, 1000);
}

async function start() {
  $("values").addEventListener("input", () => { showCount(); $("example").value = ""; });
  $("file").addEventListener("change", (event) => readFile(event.target.files[0]));
  $("column").addEventListener("change", (event) => { if (state.table) setValues(state.table[Number(event.target.value)].values); });
  $("example").addEventListener("change", (event) => { if (event.target.value !== "") loadExample(event.target.value); });
  $("run").addEventListener("click", run);
  $("download").addEventListener("click", download);
  $("adjusted").addEventListener("change", draw);
  const box = $("chart");
  box.addEventListener("keydown", (event) => {
    if (!view) return;
    const big = Math.max(1, Math.round(view.n / 20)), at = state.hover === null ? 0 : state.hover;
    const moves = { ArrowLeft: at - (event.shiftKey ? big : 1), ArrowRight: at + (event.shiftKey ? big : 1), Home: 0, End: view.n - 1 };
    if (event.key === "Escape") { point(null); return; }
    if (!(event.key in moves)) return;
    event.preventDefault();
    point(moves[event.key]);
  });
  box.addEventListener("focus", () => { if (view && state.hover === null) point(0); });
  box.addEventListener("blur", () => point(null));
  let frame = 0;
  new ResizeObserver(() => { cancelAnimationFrame(frame); frame = requestAnimationFrame(draw); }).observe(box);

  try {
    const response = await fetch("api/info");
    if (response.ok) state.info = await response.json();
  } catch (error) { /* the page works without the examples */ }
  $("limits").textContent = state.info.min_points + " to " + whole.format(state.info.max_points);
  const select = $("example");
  for (const example of state.info.examples || []) {
    const option = html("option", null, truthText(example), select);
    option.value = String(example.id);
  }
  if (!(state.info.examples || []).length) select.closest("label").hidden = true;
  showCount();
  /* A link can carry the choices: ?example=2&events=cnn_bilstm&gate=balanced&contextual=1&seasonality=0&at=385 */
  const query = new URLSearchParams(location.search);
  for (const id of ["events", "gate"]) {
    if ([...$(id).options].some((option) => option.value === query.get(id))) $(id).value = query.get(id);
  }
  if (query.get("contextual") === "1") $("contextual").checked = true;
  if (query.get("seasonality") === "0") $("deseasonalize").checked = false;
  const asked = query.get("example");
  if (asked !== null && /^\d+$/.test(asked) && Number(asked) >= 1 && Number(asked) <= (state.info.examples || []).length) {
    select.value = String(Number(asked) - 1);
    await loadExample(Number(asked) - 1);
    if (/^\d+$/.test(query.get("at") || "")) point(Number(query.get("at")));
  }
}

start();
