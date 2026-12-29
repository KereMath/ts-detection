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
const SOURCES = { unet: "the U-Net segmentation network", cnn_bilstm: "the CNN–BiLSTM models" };
/* Files of these kinds are read by the server; every other file is read here as text. */
const SERVER_FILES = ["xlsx", "xls", "parquet", "npz", "npy"];
const KINDS = "Use CSV, TXT, XLSX, XLS, Parquet or NPZ.";
const SVG = "http://www.w3.org/2000/svg";
const state = {
  info: { min_points: 50, max_points: 10000, max_upload: 5000000, examples: [] },
  values: [], result: null, asked: null, table: null, note: "", tableNote: "", hover: null,
  example: null,      // the example the values came from, as long as they are unchanged
  open: {},           // score panels that the visitor opened or folded by hand
  peaks: {},          // highest score of every event type in the result
};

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
function cycles(periods, sentence) {
  const text = periods.length === 1 ? "a seasonal cycle of " + periods[0] + " steps" : "seasonal cycles of " + listed(periods.map(String)) + " steps";
  return sentence ? text.charAt(0).toUpperCase() + text.slice(1) + (periods.length === 1 ? " was" : " were") : text;
}
function choice(name) { return document.querySelector('input[name="' + name + '"]:checked').value; }
function choose(name, value) {
  const node = [...document.querySelectorAll('input[name="' + name + '"]')].find((input) => input.value === value);
  if (node) node.checked = true;
}

/* A small line of a series, for the example cards and the preview of what was entered. */
function spark(node, values) {
  node.textContent = "";
  if (!values || values.length < 2) return;
  const box = node.viewBox.baseVal, pad = 3;
  let low = Infinity, high = -Infinity;
  for (const value of values) { if (value < low) low = value; if (value > high) high = value; }
  const span = high - low || 1, step = (box.width - 2 * pad) / (values.length - 1);
  const points = values.map((value, i) => (pad + i * step).toFixed(1) + "," + (box.height - pad - ((value - low) / span) * (box.height - 2 * pad)).toFixed(1));
  svg("path", { class: "spark-line", d: "M" + points.join("L") }, node);
}

/* ---------- input ---------- */

/* Text -> numbers. Entries are separated by white space, semicolons or commas. Two ways of writing a number with a
   comma are recognised when every entry fits them: 12,5 and 1.234,5 (decimal comma, points between the thousands),
   and 1,234.5 (commas between the thousands). `reading` says which one was used, so that the page can say so. */
const READINGS = {
  comma: "Commas were read as decimal commas.",
  "comma and points": "Commas were read as decimal commas and points as marks between thousands: 1.234,5 is 1234.5.",
  thousands: "Commas were read as marks between thousands: 1,234.5 is 1234.5.",
};
function parseNumbers(text) {
  let source = text.trim();
  if (!source) return { values: [], bad: [], reading: null };
  const entries = source.split(/[\s;]+/).filter(Boolean);
  let reading = null;
  if (entries.length > 1) {
    if (entries.every((entry) => /^[-+]?(\d{1,3}(\.\d{3})+|\d+)(,\d+)?([eE][-+]?\d+)?$/.test(entry)) && entries.some((entry) => /,\d/.test(entry))) {
      reading = entries.some((entry) => entry.includes(".")) ? "comma and points" : "comma";
      source = entries.map((entry) => entry.replace(/\./g, "").replace(",", ".")).join(" ");
    } else if (entries.every((entry) => /^[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?([eE][-+]?\d+)?$/.test(entry)) && entries.some((entry) => /,\d{3}\./.test(entry))) {
      reading = "thousands";
      source = entries.map((entry) => entry.replace(/,/g, "")).join(" ");
    }
  }
  const values = [], bad = [];
  for (const token of source.split(/[\s,;]+/).filter(Boolean)) {
    const value = Number(token);
    if (Number.isFinite(value)) values.push(value); else bad.push(token);
  }
  return { values, bad, reading };
}

/* A text file with a header row -> its numeric columns. Returns null when the file is a plain list of numbers. */
function parseTable(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim());
  if (lines.length < 2 || !/[A-Za-z_]/.test(lines[0])) return null;
  const delimiter = ["\t", ";", ","].find((mark) => lines[0].includes(mark));
  const split = (line) => (delimiter ? line.split(delimiter) : [line]).map((cell) => cell.trim().replace(/^"|"$/g, ""));
  const header = split(lines[0]);
  const rows = lines.slice(1).map(split);
  const toNumber = (cell) => {          /* where the comma does not separate the cells, it can belong to the number */
    if (delimiter === ",") return Number(cell);
    if (/^[-+]?\d{1,3}(\.\d{3})+,\d+$/.test(cell) || /^[-+]?\d{1,3}(\.\d{3}){2,}$/.test(cell)) return Number(cell.replace(/\./g, "").replace(",", "."));
    if (/^[-+]?\d{1,3}(,\d{3})+\.\d+$/.test(cell) || /^[-+]?\d{1,3}(,\d{3}){2,}$/.test(cell)) return Number(cell.replace(/,/g, ""));
    return Number(cell.replace(",", "."));
  };
  const columns = [];
  header.forEach((name, j) => {
    const cells = rows.map((row) => row[j]).filter((cell) => cell !== undefined && cell !== "");
    const numbers = cells.map(toNumber).filter(Number.isFinite);
    if (cells.length && numbers.length >= 0.9 * cells.length)
      columns.push({ name: name || "column " + (j + 1), values: numbers, skipped: cells.length - numbers.length });
  });
  return columns.length ? columns : null;
}

function notNumbers(bad) {
  return plural(bad.length, "entry") + (bad.length === 1 ? " is not a number" : " are not numbers") + ", for example “" + bad[0].slice(0, 20) + "”.";
}

/* What was entered, and what stands in the way of analysing it: entries that are not numbers ("bad"), too many
   values ("long") or too few ("short"). */
function current() {
  const parsed = parseNumbers($("values").value);
  const { min_points: low, max_points: high } = state.info;
  const count = parsed.values.length;
  let problem = null, kind = null;
  if (parsed.bad.length) { kind = "bad"; problem = notNumbers(parsed.bad); }
  else if (count < low || count > high) {
    kind = count > high ? "long" : "short";
    problem = "The series has " + whole.format(count) + " values; this page accepts " + low + " to " + whole.format(high) + ".";
  }
  return { values: parsed.values, problem, kind, reading: parsed.reading, bad: parsed.bad };
}

function showCount() {
  const { values, reading, bad, kind } = current();
  let text = "No values yet.";
  if (values.length) {
    let low = Infinity, high = -Infinity;
    for (const value of values) { if (value < low) low = value; if (value > high) high = value; }
    text = whole.format(values.length) + " values, from " + number(low) + " to " + number(high) + ".";
    if (reading) text += " " + READINGS[reading];
  }
  if (state.note) text += " " + state.note;
  $("count").textContent = text;
  spark($("preview"), bad.length ? [] : thin(values, 120).map((pair) => pair[1]));
  showNotice(kind, values, bad);
}

/* The problem with what was entered, said as soon as it is there, with what can be done about it. */
function showNotice(kind, values, bad) {
  const { min_points: low, max_points: high } = state.info;
  const actions = $("notice-actions"), count = values.length;
  actions.textContent = "";
  const offer = (label, act) => {
    const button = html("button", "quiet", label, actions);
    button.type = "button";
    button.addEventListener("click", act);
  };
  let text = "";
  if (kind === "bad") {
    const one = bad.length === 1;
    text = notNumbers(bad);
    if (count) offer("Skip " + (one ? "it" : "them") + (count >= low && count <= high ? " and analyze" : ""), () => keep(values,
      plural(bad.length, "entry") + " that " + (one ? "was not a number was" : "were not numbers were") + " skipped; the time steps count the values that are left."));
  } else if (kind === "long") {
    text = whole.format(count) + " values: " + whole.format(count - high) + " more than this page takes.";
    offer("Analyze the first " + whole.format(high), () => keep(values.slice(0, high), "These are the first " + whole.format(high) + " of " + whole.format(count) + " values."));
    offer("Analyze the last " + whole.format(high), () => keep(values.slice(-high), "These are the last " + whole.format(high) + " of " + whole.format(count) + " values; time step 0 is the first of them."));
  } else if (kind === "short" && count) {
    text = plural(count, "value") + ": this page needs at least " + low + ".";
  }
  $("notice-text").textContent = text;
  $("notice").hidden = !text;
}

/* The visitor chose what to do with what cannot be used: the box is rewritten with the values that are kept. */
function keep(values, note) {
  markExample(null);
  state.example = null;
  state.note = (state.note + " " + note).trim();
  setValues(values);
  if (!current().problem) run();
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

function markExample(id) {
  for (const card of $("examples").children) card.setAttribute("aria-pressed", String(card.dataset.id === String(id)));
}

function forget() {            /* what was entered no longer comes from an example or a file */
  markExample(null);
  state.example = null;
  state.table = null;
  state.note = "";
  state.tableNote = "";
  $("column-field").hidden = true;
  $("file-name").hidden = true;
}

function exampleCard(example) {
  const truth = example.truth;
  const card = html("button", "example", null, $("examples"));
  card.type = "button";
  card.dataset.id = String(example.id);
  card.setAttribute("aria-pressed", "false");
  const line = svg("svg", { class: "spark", viewBox: "0 0 160 40", preserveAspectRatio: "none", "aria-hidden": "true" }, card);
  /* the name of the series: on a stationary base it is what the series carries */
  const carries = truth.events.length > 0 || truth.seasonal_periods.length > 0;
  html("span", "example-title", example.name || NAMES[truth.base] || truth.base, card);
  const parts = [];
  if (truth.base === "stationary") parts.push(carries ? "stationary base" : "no event, no cycle");
  if (truth.seasonal_periods.length) parts.push("cycle of " + listed(truth.seasonal_periods.map(String)) + " steps");
  if (parts.length) html("span", "example-sub", parts.join(" · "), card);
  html("span", "example-sub", whole.format(example.length) + " points", card);
  card.title = "Example " + (example.id + 1) + ": the true labels of the series";
  card.addEventListener("click", () => loadExample(example.id));
  spark(line, example.preview);
}

async function loadExample(id) {
  setStatus("Loading the example…");
  try {
    const response = await fetch("api/examples/" + encodeURIComponent(id));
    if (!response.ok) throw new Error("The example could not be loaded.");
    const body = await response.json();
    forget();
    markExample(id);
    state.example = state.info.examples.find((example) => example.id === id) || null;
    setValues(body.values);
    await run();
  } catch (error) { setStatus(error.message, true); }
}

/* The column to start with: the last one that is not a row counter. */
function firstChoice(columns) {
  const counter = (values) => values.length > 2 && values.slice(1, 60).every((value, i) => value - values[i] === 1);
  for (let j = columns.length - 1; j >= 0; j--) if (!counter(columns[j].values)) return j;
  return columns.length - 1;
}

function useColumn(j) {
  const column = state.table[j];
  state.note = column.skipped ? plural(column.skipped, "cell") + " that " + (column.skipped === 1 ? "is" : "are") + " not a number " + (column.skipped === 1 ? "was" : "were") + " skipped." : "";
  if (state.tableNote) state.note = (state.note + " " + state.tableNote).trim();
  setValues(column.values);
}

async function readFile(file) {
  if (!file) return;
  const kind = (/\.([A-Za-z0-9]+)$/.exec(file.name) || ["", ""])[1].toLowerCase();
  if (file.size > state.info.max_upload) { setStatus("The file is larger than 5 MB.", true); return; }
  forget();
  $("file-name").textContent = file.name;
  $("file-name").hidden = false;
  try {
    let columns = null, note = "", prefer = "last";
    if (SERVER_FILES.includes(kind)) {
      setStatus("Reading the file…");
      const response = await fetch("api/read?name=" + encodeURIComponent(file.name), {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The file could not be read (" + response.status + ").");
      columns = body.columns;
      prefer = body.prefer;
      note = [body.note, body.more ? "Only the first " + columns.length + " columns of numbers are offered." : ""].filter(Boolean).join(" ");
    } else {
      const text = await file.text();
      if (text.slice(0, 4000).includes("\u0000")) throw new Error("This is not a text file. " + KINDS);
      columns = parseTable(text);
      if (!columns) {
        $("values").value = text;
        showCount();
        setStatus("");
        await run();
        return;
      }
    }
    const select = $("column");
    select.textContent = "";
    state.table = columns;
    state.tableNote = note;
    columns.forEach((column, j) => { html("option", null, column.name, select).value = String(j); });
    const first = prefer === "first" ? 0 : firstChoice(columns);
    select.value = String(first);
    $("column-field").hidden = columns.length < 2;
    useColumn(first);
    setStatus("");
    await run();
  } catch (error) {
    $("file-name").hidden = true;
    setStatus(error.message || "The file could not be read.", true);
  }
}

/* ---------- request ---------- */

let asking = 0;      // the number of the latest request: an answer to an earlier one is dropped
let live = null;     // the request that is on its way: its ticket for the server, and the handle that ends it

function chosen() {
  return { deseasonalize: $("deseasonalize").checked, gate: choice("gate"), events: choice("events"), contextual: $("contextual").checked };
}

/* A name for one request that nobody else can guess: with it the page asks where its series stands and can give it up. */
function ticket() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/* What the server says about a series on its way, in words: its place in the line or the step it is at. The steps
   are the ones the detector takes for the options that were sent, in the order it takes them. */
function standing(where, asked, seconds) {
  if (where.stage === "waiting") {
    return { main: "Waiting in line", sub: where.ahead > 0 ? where.ahead + " series ahead of yours" : "Yours is next" };
  }
  if (where.stage === "starting") return { main: "Loading the networks", sub: "" };
  const plan = [];
  if (asked.deseasonalize) plan.push("seasonality");
  plan.push("networks", "gate");
  if (asked.events === "cnn_bilstm") plan.push("event_models");
  if (asked.contextual) plan.push("contextual");
  const at = plan.indexOf(where.stage);
  if (at < 0) return null;
  const part = where.part ? " " + where.part[0] + " of " + where.part[1] : "";
  const words = {
    seasonality: "Seasonality step", networks: "U-Net" + part, gate: "Stationarity gate",
    event_models: "CNN–BiLSTM model" + part, contextual: "Contextual anomalies",
  };
  return {
    main: "Step " + (at + 1) + " of " + plan.length + ": " + words[where.stage],
    sub: where.stage !== "seasonality" ? ""
      : seconds < 30 ? "Looking for a repeating cycle; most of the wait is here"
        : "A long series with a strong cycle can take a minute; Stop ends it",
  };
}

/* The visitor gives the series up: the request ends here, and the server is told so that the next series can go. */
function stop() {
  const here = live;
  if (!here) return;
  here.stopped = true;
  here.controller.abort();
  fetch("api/stop/" + here.ticket, { method: "POST", keepalive: true }).catch(() => {});
}

/* The options were changed after the result was made: said where they are, with a way to run again. */
function showAgain() {
  const now = chosen(), was = state.asked;
  $("again").hidden = !state.result || !was || Object.keys(now).every((name) => now[name] === was[name]);
}

async function run() {
  const { values, problem, kind } = current();
  if (problem) {
    const choices = (kind === "bad" && values.length > 0) || kind === "long";
    setStatus(problem + (choices ? " What can be done is under the series." : ""), true);
    if (choices) $("notice").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  if (live) { const old = live; live = null; old.stopped = true; old.controller.abort(); fetch("api/stop/" + old.ticket, { method: "POST", keepalive: true }).catch(() => {}); }
  const mine = ++asking;
  const here = live = { ticket: ticket(), controller: new AbortController(), stopped: false };
  const button = $("run");
  button.disabled = true;
  button.classList.add("busy");
  button.textContent = "Analyzing";
  $("stop").hidden = false;
  for (const id of ["verdict", "result"]) $(id).classList.add("stale");
  const long = values.length > 2000;
  setStatus(long ? "A long series usually takes 5 to 30 seconds; one with a strong cycle can take a minute." : "");
  /* the wait is shown wherever the page is scrolled to: the step, the seconds that have passed, and a way out */
  const started = performance.now();
  const points = whole.format(values.length) + " points";
  $("toast-text").textContent = "Analyzing " + points;
  $("toast-sub").textContent = long ? "Usually 5 to 30 seconds" : "";
  $("toast-time").textContent = "";
  const waiting = setTimeout(() => { $("toast").hidden = false; }, 400);
  const clock = setInterval(() => { $("toast-time").textContent = Math.round((performance.now() - started) / 1000) + " s"; }, 250);
  const asked = Object.assign(chosen(), { example: state.example });
  let looking = false, said = "";
  const watch = setInterval(async () => {
    if (looking || live !== here) return;
    looking = true;
    try {
      const response = await fetch("api/progress/" + here.ticket);
      const words = response.ok ? standing(await response.json(), asked, (performance.now() - started) / 1000) : null;
      if (words && live === here) {
        $("toast-text").textContent = words.main;
        $("toast-sub").textContent = words.sub || points;
        if (words.main !== said) { said = words.main; setStatus(words.main + "." + (words.sub ? " " + words.sub + "." : "")); }
      }
    } catch (error) { /* the answer itself says what went wrong */ }
    looking = false;
  }, 600);
  try {
    const response = await fetch("api/predict", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Ticket": here.ticket }, signal: here.controller.signal,
      body: JSON.stringify({ values, deseasonalize: asked.deseasonalize, gate: asked.gate, events: asked.events, contextual: asked.contextual }),
    });
    const body = await response.json().catch(() => ({}));
    if (mine !== asking) return;
    if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The request failed (" + response.status + ").");
    const first = !state.result;
    state.values = values;
    state.result = body;
    state.asked = asked;
    state.hover = null;
    state.open = {};
    $("adjusted").checked = false;
    render();
    showAgain();
    setStatus(response.headers.get("X-Answer") === "kept"
      ? "This example was analysed earlier, in " + number(body.seconds, 1) + " s; its answer was kept."
      : "Done in " + number(body.seconds, 1) + " s.");
    const top = $("verdict");
    top.classList.remove("fresh");
    void top.offsetWidth;
    top.classList.add("fresh");
    if (first || top.getBoundingClientRect().top < 0 || top.getBoundingClientRect().top > window.innerHeight * 0.6)
      top.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    if (mine === asking) {
      if (here.stopped) setStatus("Stopped: the series was not analysed.");
      else setStatus(error.message || "The request failed.", true);
    }
  } finally {
    clearTimeout(waiting);
    clearInterval(clock);
    clearInterval(watch);
    if (live === here) live = null;
    if (mine === asking) {
      $("toast").hidden = true;
      $("stop").hidden = true;
      button.disabled = false;
      button.classList.remove("busy");
      button.textContent = "Analyze";
      for (const id of ["verdict", "result"]) $(id).classList.remove("stale");
    }
  }
}

/* ---------- result ---------- */

function step(id, text, mode) {
  const node = $(id), out = node.querySelector(".step-out");
  out.textContent = text;
  out.hidden = false;
  node.classList.toggle("muted", mode === "muted");
  node.classList.toggle("decided", mode === "decided");
}

/* Where the answer and the label of an example part ways: base type, event types, seasonal cycle. The label holds
   no locations, so these are compared by name. */
function differences(truth, r, counts) {
  const notes = [], lower = (name) => (NAMES[name] || name).toLowerCase();
  const steps = (periods) => listed(periods.map(String)) + " steps";
  if (truth.base !== r.base)
    notes.push("Base type: the label says " + lower(truth.base) + ", the detector says " + lower(r.base) + (r.gate_fired ? " (set by the gate)" : "") + ".");
  const missed = ORDER.filter((name) => truth.events.includes(name) && !counts[name]);
  const extra = ORDER.filter((name) => counts[name] && !truth.events.includes(name));
  if (missed.length) notes.push("In the label but not found: " + listed(missed.map(lower)) + ".");
  if (extra.length) notes.push("Found but not in the label: " + listed(extra.map((name) => plural(counts[name], lower(name)))) + ".");
  const had = truth.seasonal_periods, got = r.seasonal_periods;
  if (!state.asked.deseasonalize) {
    if (had.length) notes.push("The label has a seasonal cycle of " + steps(had) + "; it was not looked for, because the seasonality step is off.");
  } else {
    const lost = had.filter((period) => !got.includes(period)), added = got.filter((period) => !had.includes(period));
    if (lost.length) notes.push("Seasonal cycle in the label but not found: " + steps(lost) + ".");
    if (added.length) notes.push("Seasonal cycle found but not in the label: " + steps(added) + ".");
  }
  return notes;
}

/* A score panel is drawn in full when an event of its type was found, or when its score comes at least half way to
   the threshold. Otherwise it is folded to one row that says how high the score went. The visitor can open or fold
   any panel; that choice lasts until the next result. */
function isQuiet(name) {
  const r = state.result, limit = r.thresholds[name];
  return !r.events.some((event) => event.type === name) && state.peaks[name].value < 0.5 * (limit === null || limit === undefined ? 1 : limit);
}
function isOpen(name) { return name in state.open ? state.open[name] : !isQuiet(name); }

function render() {
  const r = state.result;
  $("verdict").hidden = false;
  $("result").hidden = false;

  const counts = {};
  for (const event of r.events) counts[event.type] = (counts[event.type] || 0) + 1;
  state.peaks = {};
  for (const name of Object.keys(r.probabilities)) {
    const p = r.probabilities[name];
    let at = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[at]) at = i;
    state.peaks[name] = { at, value: p[at] };
  }

  /* The name of the series. On a stationary base a series is named by what it carries: "stationary" alone
     means a stationary base with no event and no seasonal cycle. */
  const name = r.name || (r.stationary ? "Stationary" : "Not stationary");
  const title = $("decision");
  title.textContent = name;
  title.classList.toggle("long", name.length > 26);
  title.classList.toggle("longer", name.length > 52);
  $("decision-badge").hidden = r.stationary;
  let reason;
  if (r.gate_fired && r.stationary) reason = "The stationarity gate scored " + number(r.gate_score, 2) + ", at or above its threshold of " + number(r.gate_threshold, 2) + ".";
  else if (r.stationary) reason = "Stationary base type, no event and no seasonal cycle.";
  else {
    const carried = ORDER.filter((key) => counts[key]).map((key) => plural(counts[key], NAMES[key].toLowerCase()));
    if (r.seasonal_periods.length) carried.unshift(cycles(r.seasonal_periods));
    if (r.base === "stationary") reason = "The base type is stationary, but the series carries " + listed(carried) + ". Such a series is named by what it carries, not by its base.";
    else reason = "The base type is " + NAMES[r.base].toLowerCase() + (carried.length ? ", and the series carries " + listed(carried) : "") + ".";
  }
  $("decision-note").textContent = reason;

  const found = $("found");
  found.textContent = "";
  for (const name of ORDER.filter((key) => counts[key])) {
    const tag = html("span", "tag c-" + name, null, found);
    html("i", null, null, tag);
    html("span", null, NAMES[name], tag);
    html("b", null, String(counts[name]), tag);
  }
  if (!r.events.length) html("span", "none", r.gate_fired ? "None reported: the gate answered" : "None found", found);
  const cycle = $("cycle");
  cycle.textContent = r.seasonal_periods.length ? listed(r.seasonal_periods.map((period) => "every " + period + " steps")).replace("e", "E")
    : state.asked.deseasonalize ? "None found" : "Not looked for: the seasonality step is off";
  cycle.classList.toggle("none", !r.seasonal_periods.length);

  /* an example comes with the label it was generated with: say whether the answer agrees with it */
  const example = state.asked.example;
  $("label-row").hidden = !example;
  if (example) {
    const notes = differences(example.truth, r, counts), cell = $("label");
    cell.textContent = "";
    html("span", "label-name", example.name, cell);
    html("span", "agreement" + (notes.length ? " differs" : ""), notes.length ? "Detector differs" : "Detector agrees", cell);
    html("p", "label-note", notes.length ? notes.join(" ") : "Same base type, event types and seasonal cycle as the label.", cell);
  }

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
  $("base-note").textContent = r.gate_fired ? "Set by the stationarity gate. The bars are the probabilities from the U-Nets." : "Probabilities from the U-Nets.";

  /* what each step did */
  const stepOn = state.asked.deseasonalize, periods = r.seasonal_periods;
  if (!stepOn) step("step-season", "Switched off", "muted");
  else if (periods.length) step("step-season", (periods.length === 1 ? "Cycle of " + periods[0] : "Cycles of " + listed(periods.map(String))) + " steps taken out");
  else step("step-season", "No cycle found");

  if (r.gate_threshold === null) step("step-gate", "Switched off", "muted");
  else if (r.gate_fired) step("step-gate", "Score " + r.gate_score.toFixed(2) + ", at or above " + number(r.gate_threshold, 2) + ": stationary, no events", "decided");
  else step("step-gate", "Score " + r.gate_score.toFixed(2) + ", below " + number(r.gate_threshold, 2) + ": the networks decide");

  if (r.gate_fired) step("step-base", "Stationary, set by the gate", "muted");
  else step("step-base", NAMES[r.base] + " (" + r.base_probabilities[r.base].toFixed(2) + ")");

  const kinds = ORDER.filter((name) => counts[name]).map((name) => plural(counts[name], NAMES[name].toLowerCase()));
  const from = r.event_source === "cnn_bilstm" ? "CNN–BiLSTM" : "U-Net";
  if (kinds.length) step("step-events", kinds.join(", ") + (r.gate_fired ? "" : " · " + from));
  else if (r.gate_fired) step("step-events", "Not reported: the gate answered", "muted");
  else step("step-events", "No event found · " + from);

  $("adjusted-field").hidden = !r.adjusted;
  $("chart-sub").textContent = whole.format(r.length) + " points. Shaded spans are the detected events."
    + (r.seasonal_periods.length ? " " + cycles(r.seasonal_periods, true) + " found and taken out before the networks read the series." : "");
  $("chart-note").textContent = "Each panel is one event type: its score at every time step, from 0 to 1, from " + (SOURCES[r.event_source] || SOURCES.unet)
    + ". The dashed line is the threshold a score must reach to count as an event. A panel whose score stays under half of its threshold is folded to one row; the names above the chart open and fold the panels."
    + " Move the pointer over the chart, or focus it and use the arrow keys, to read the value and all the scores at a time step.";

  /* one button per event type above the chart: it opens or folds the panel of that type */
  const chips = $("panel-chips"), types = ORDER.filter((name) => r.probabilities[name]);
  chips.textContent = "";
  $("panels").hidden = !types.length;
  for (const name of types) {
    const chip = html("button", "chip-toggle c-" + name, null, chips);
    chip.type = "button";
    chip.dataset.name = name;
    html("i", null, null, chip);
    html("span", null, NAMES[name] || name, chip);
    chip.addEventListener("click", () => { state.open[name] = !isOpen(name); draw(); });
  }
  $("save-events").disabled = !r.events.length;
  $("chart").setAttribute("aria-label", "Line chart of the series with " + plural(r.events.length, "detected event") + ". The events are listed in the table below.");

  const body = $("events-table").querySelector("tbody");
  body.textContent = "";
  for (const event of r.events) {
    const row = html("tr", null, null, body);
    row.tabIndex = 0;
    const show = () => { $("chart").scrollIntoView({ behavior: "smooth", block: "center" }); point(event.location); };
    row.addEventListener("click", show);
    row.addEventListener("keydown", (pressed) => { if (pressed.key === "Enter" || pressed.key === " ") { pressed.preventDefault(); show(); } });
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
    ? "Time steps count from 0. Start and end bound the event; the end is not part of it. Choose a row to see it on the chart."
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
  const every = ORDER.filter((name) => r.probabilities[name]);
  const lanes = every.filter(isOpen), folded = every.filter((name) => !isOpen(name));
  for (const chip of $("panel-chips").children) chip.setAttribute("aria-pressed", String(isOpen(chip.dataset.name)));
  const all = $("panels-all");
  all.hidden = !folded.length && !every.some(isQuiet);
  all.textContent = folded.length ? "Open all" : "Fold the quiet ones";
  const width = Math.max(320, Math.floor(box.clientWidth));
  const margin = { left: 54, right: 12, top: 24, bottom: 36 };
  /* an event type has a panel of its own: a heading line, then the plot of its score */
  const mainHeight = 230, laneHead = 24, laneHeight = 84, laneGap = 26, gap = 44;
  const plotWidth = width - margin.left - margin.right;
  const narrow = plotWidth < 430;
  const rowHeight = narrow ? 42 : 26, rowGap = 6;       /* a folded panel: one row under the last time axis */
  const mainBottom = margin.top + mainHeight;
  const lanesTop = mainBottom + gap;
  const bottom = lanes.length ? lanesTop + lanes.length * (laneHead + laneHeight + laneGap) - laneGap : mainBottom;
  const rowsTop = bottom + margin.bottom + 24;
  const height = folded.length ? rowsTop + folded.length * (rowHeight + rowGap) - rowGap + 6 : bottom + margin.bottom;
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
  for (const edge of lanes.length ? [mainBottom, bottom] : [mainBottom]) {      /* under the series and under the last panel */
    for (const value of xTicks.values) {
      if (value !== Math.round(value)) continue;
      svg("line", { class: "axis", x1: x(value), x2: x(value), y1: edge, y2: edge + 4 }, root);
      svg("text", { class: "tick", x: x(value), y: edge + 17, "text-anchor": "middle" }, root).textContent = whole.format(value);
    }
  }
  svg("text", { class: "tick", x: width - margin.right, y: bottom + margin.bottom - 3, "text-anchor": "end" }, root).textContent = "time step";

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

  /* one panel per event type: its score at every time step, the threshold of the decision, and the events found */
  const marks = [];
  lanes.forEach((name, k) => {
    const top = lanesTop + k * (laneHead + laneHeight + laneGap), plotTop = top + laneHead, base = plotTop + laneHeight;
    const p = r.probabilities[name], scale = (value) => base - value * (laneHeight - 12);
    const group = svg("g", { class: "lane c-" + name }, root);
    svg("rect", { class: "swatch", x: margin.left, y: top + 3, width: 11, height: 11, rx: 3 }, group);
    svg("text", { class: "lane-name", x: margin.left + 17, y: top + 13 }, group).textContent = NAMES[name] || name;
    svg("rect", { class: "lane-bg", x: margin.left, y: plotTop, width: plotWidth, height: laneHeight, rx: 6 }, group);
    for (const span of spans) {
      if (span.event.type === name) svg("rect", { class: "band", x: span.left, y: plotTop, width: span.right - span.left, height: laneHeight }, group);
    }
    for (const value of [0.5, 1]) svg("line", { class: "lane-grid", x1: margin.left, x2: width - margin.right, y1: scale(value), y2: scale(value) }, group);
    for (const value of [0, 0.5, 1]) svg("text", { class: "tick", x: margin.left - 8, y: scale(value) + 4, "text-anchor": "end" }, group).textContent = String(value);
    const points = thin(p, plotWidth).map(([i, value]) => x(i).toFixed(1) + "," + scale(value).toFixed(1));
    svg("path", { class: "wash", d: "M" + x(0).toFixed(1) + "," + base + "L" + points.join("L") + "L" + x(n - 1).toFixed(1) + "," + base + "Z" }, group);
    svg("line", { class: "axis", x1: margin.left, x2: width - margin.right, y1: base, y2: base }, group);
    const threshold = r.thresholds[name];
    if (threshold !== null && threshold !== undefined) {
      svg("line", { class: "threshold", x1: margin.left, x2: width - margin.right, y1: scale(threshold), y2: scale(threshold) }, group);
      svg("line", { class: "threshold", x1: width - margin.right - 102, x2: width - margin.right - 82, y1: top + 9, y2: top + 9 }, group);
      svg("text", { class: "lane-note", x: width - margin.right, y: top + 13, "text-anchor": "end" }, group).textContent = "threshold " + threshold.toFixed(2);
    } else {
      svg("text", { class: "lane-note", x: width - margin.right, y: top + 13, "text-anchor": "end" }, group).textContent = "no fixed threshold";
    }
    svg("path", { class: "trace", d: "M" + points.join("L") }, group);
    marks.push({ p, scale, dot: svg("circle", { class: "lane-dot", r: 4, visibility: "hidden" }, group) });
  });

  /* the folded panels: the name of the type and how high its score went */
  if (folded.length) {
    svg("text", { class: "tick quiet-head", x: margin.left, y: rowsTop - 9 }, root).textContent =
      narrow || !folded.every(isQuiet) ? "Folded panels. Choose a row to open it." : "Folded panels: the score stays under half of the threshold. Choose a row to open it.";
    folded.forEach((name, k) => {
      const top = rowsTop + k * (rowHeight + rowGap), found = state.peaks[name], limit = r.thresholds[name];
      const group = svg("g", { class: "quiet-row c-" + name }, root);
      svg("rect", { class: "lane-bg", x: margin.left, y: top, width: plotWidth, height: rowHeight, rx: 6 }, group);
      svg("rect", { class: "swatch", x: margin.left + 10, y: top + 8, width: 10, height: 10, rx: 3 }, group);
      svg("text", { class: "quiet-name", x: margin.left + 27, y: top + 17 }, group).textContent = NAMES[name] || name;
      const note = "highest score " + found.value.toFixed(2) + " at step " + whole.format(found.at)
        + (limit === null || limit === undefined ? "" : " · threshold " + limit.toFixed(2));
      svg("text", narrow ? { class: "lane-note", x: margin.left + 27, y: top + 33 }
        : { class: "lane-note", x: width - margin.right - 10, y: top + 17, "text-anchor": "end" }, group).textContent = note;
      group.addEventListener("click", () => { state.open[name] = true; draw(); });
    });
  }

  /* hover layer */
  const cross = svg("line", { class: "cross", y1: margin.top, y2: bottom, visibility: "hidden" }, root);
  const cursor = svg("circle", { class: "cursor", r: 4, visibility: "hidden" }, root);
  const hit = svg("rect", { class: "hit", x: margin.left - half, y: margin.top, width: plotWidth + 2 * half, height: bottom - margin.top }, root);
  const tip = html("div", "tooltip", null, box);
  tip.hidden = true;
  view = { n, x, y, series, every, marks, width, height, margin, plotWidth, cross, cursor, tip, root };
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
  const { n, x, y, series, every, marks, width, cross, cursor, tip, root } = view;
  const r = state.result;
  if (i === null || !Number.isFinite(i)) {
    state.hover = null;
    cross.setAttribute("visibility", "hidden"); cursor.setAttribute("visibility", "hidden"); tip.hidden = true;
    for (const mark of marks) mark.dot.setAttribute("visibility", "hidden");
    return;
  }
  i = Math.max(0, Math.min(n - 1, i));
  state.hover = i;
  cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
  cursor.setAttribute("cx", x(i)); cursor.setAttribute("cy", y(series[i])); cursor.setAttribute("visibility", "visible");
  for (const mark of marks) {
    mark.dot.setAttribute("cx", x(i)); mark.dot.setAttribute("cy", mark.scale(mark.p[i])); mark.dot.setAttribute("visibility", "visible");
  }

  tip.textContent = "";
  html("div", "tip-head", "Time step " + whole.format(i), tip);
  const value = html("div", "tip-row", null, tip);
  html("i", "key", null, value);
  html("strong", null, number(series[i], 4), value);
  html("span", null, "value", value);
  for (const name of every) {            /* every type, also those whose panel is folded */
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

function save(name, blob) {
  const link = html("a", null, null, document.body);
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => { URL.revokeObjectURL(link.href); link.remove(); }, 1000);
}
function table(rows) { return new Blob([rows.map((row) => row.join(",")).join("\r\n") + "\r\n"], { type: "text/csv" }); }

function download() {
  if (!state.result) return;
  save("ts-detection-result.json", new Blob([JSON.stringify({ values: state.values, result: state.result })], { type: "application/json" }));
}

/* The events as a table: one row per event, the columns of the table on the page. */
function saveEvents() {
  const r = state.result;
  if (!r) return;
  save("ts-detection-events.csv", table([["type", "start", "end", "location", "score"],
    ...r.events.map((event) => [event.type, event.start, event.end, event.location, event.score])]));
}

/* What the chart shows as a table: one row per time step, the value and the score of every event type. */
function saveScores() {
  const r = state.result;
  if (!r) return;
  const types = ORDER.filter((name) => r.probabilities[name]);
  const rows = [["time_step", "value", ...(r.adjusted ? ["after_seasonality_step"] : []), ...types]];
  state.values.forEach((value, i) => rows.push([i, value, ...(r.adjusted ? [r.adjusted[i]] : []), ...types.map((name) => r.probabilities[name][i])]));
  save("ts-detection-scores.csv", table(rows));
}

/* The chart as a picture. The drawing is copied with its colours written into it, because a picture does not see
   the style sheet of the page; a line with the name of the series and one with the settings are added. The picture
   is always the light one, for a document or a slide, also when the page is shown dark. */
const PAINT = ["fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-linecap", "stroke-linejoin", "opacity", "font-family", "font-size", "font-weight"];
function saveChart() {
  const r = state.result;
  if (!r || !view) return;
  point(null);
  const paper = document.querySelector(".viz-root");
  const live = view.root, copy = live.cloneNode(true);
  const pad = 20, head = 50, foot = 34, width = view.width + 2 * pad, height = head + view.height + foot;
  const out = svg("svg", { viewBox: "0 0 " + width + " " + height, width, height });
  paper.classList.add("paper");                 /* the light colours, for as long as they are read */
  try {
    const from = live.querySelectorAll("*"), to = copy.querySelectorAll("*");
    from.forEach((node, k) => {
      if (["hit", "cross", "cursor", "lane-dot"].some((name) => node.classList.contains(name))) { to[k].setAttribute("data-drop", ""); return; }
      const style = getComputedStyle(node);
      for (const name of PAINT) to[k].setAttribute(name, style.getPropertyValue(name));
      to[k].removeAttribute("class");
    });
    for (const node of copy.querySelectorAll("[data-drop]")) node.remove();

    const page = getComputedStyle($("chart")), colour = (name) => page.getPropertyValue(name).trim();
    const text = (content, attributes) => {
      svg("text", Object.assign({ "font-family": page.getPropertyValue("font-family"), "font-size": 12, fill: colour("--text-secondary") }, attributes), out).textContent = content;
    };
    svg("rect", { width, height, fill: colour("--surface-1") }, out);
    text(r.name, { x: pad, y: 30, "font-size": 17, "font-weight": 650, fill: colour("--text-primary") });
    text(whole.format(r.length) + " points" + ($("adjusted").checked && r.adjusted ? ", after the seasonality step" : ""), { x: width - pad, y: 30, "text-anchor": "end" });
    const body = svg("g", { transform: "translate(" + pad + "," + head + ")" }, out);
    while (copy.firstChild) body.appendChild(copy.firstChild);
    const gate = r.gate_threshold === null ? "gate off" : "gate threshold " + number(r.gate_threshold, 2);
    text("ts-detection" + (state.info.version ? " " + state.info.version : "") + " · events from " + (SOURCES[r.event_source] || SOURCES.unet) + " · " + gate
      + (state.asked.deseasonalize ? "" : " · seasonality step off"), { x: pad, y: height - 13, "font-size": 11 });
  } finally { paper.classList.remove("paper"); }

  const source = new XMLSerializer().serializeToString(out);
  const asDrawing = () => save("ts-detection-chart.svg", new Blob([source], { type: "image/svg+xml" }));
  const image = new Image();
  image.onload = () => {
    try {
      const canvas = document.createElement("canvas"), scale = 2;
      canvas.width = width * scale;
      canvas.height = height * scale;
      canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => (blob ? save("ts-detection-chart.png", blob) : asDrawing()), "image/png");
    } catch (error) { asDrawing(); }             /* a browser that will not turn the drawing into a PNG gives the SVG */
  };
  image.onerror = asDrawing;
  image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(source);
}

/* The code that asks the package the same question, with the settings as they stand on the page. */
function showCode() {
  const events = choice("events"), gate = choice("gate"), options = [];
  if (events === "cnn_bilstm") options.push('events="cnn_bilstm"');
  if (gate === "balanced") options.push('gate_threshold="balanced"');
  if (gate === "off") options.push("gate_threshold=None");
  if ($("contextual").checked) options.push("contextual=True");
  if (!$("deseasonalize").checked) options.push("deseasonalize=False");
  $("install-code").textContent = events === "cnn_bilstm" || $("contextual").checked ? 'pip install "tsdetect[event-models]"' : "pip install tsdetect";
  $("python-code").textContent = [
    "import numpy as np",
    "from tsdetect import Detector",
    "",
    'x = np.loadtxt("series.csv")          # your series, one value per line',
    "result = Detector().predict(" + ["x", ...options].join(", ") + ")",
    "",
    "print(result.base, result.seasonal_periods, result.stationary)",
    "for event in result.events:",
    "    print(event.type, event.start, event.end, event.score)",
  ].join("\n");
}

/* The drawings of "What the names mean". They are made here from fixed seeds; they are not output of the detector. */
const SKETCHES = ["stationary", "deterministic_trend", "stochastic_trend", "volatility", "point_anomaly", "collective_anomaly",
  "mean_shift", "variance_shift", "trend_shift", "contextual_anomaly", "seasonal_cycle"];
function sketchOf(kind) {
  let a = (101 + 37 * SKETCHES.indexOf(kind)) >>> 0;
  const uniform = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const z = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  const n = 120, x = [];
  let level = 0, mark = null;
  for (let i = 0; i < n; i++) { level = 0.5 * level + z(); x.push(level); }            /* a stationary series to start from */
  const each = (change) => { for (let i = 0; i < n; i++) x[i] = change(x[i], i); };
  if (kind === "deterministic_trend") each((v, i) => v + 0.09 * i);
  else if (kind === "stochastic_trend") { let walk = 0; each(() => (walk += z())); }
  else if (kind === "volatility") each((v, i) => (0.3 + 2.1 * Math.exp(-(((i - 36) / 9) ** 2)) + 1.6 * Math.exp(-(((i - 92) / 7) ** 2))) * z());
  else if (kind === "point_anomaly") { x[78] += 7; mark = [77, 79]; }
  else if (kind === "collective_anomaly") { each((v, i) => (i >= 58 && i <= 75 ? 3.6 + 0.3 * v : v)); mark = [58, 75]; }
  else if (kind === "mean_shift") { each((v, i) => (i >= 70 ? v + 4.4 : v)); mark = [67, 72]; }
  else if (kind === "variance_shift") { each((v, i) => (i >= 66 ? 3.6 * v : v)); mark = [63, 68]; }
  else if (kind === "trend_shift") { each((v, i) => 0.6 * v + (i >= 62 ? 0.16 * (i - 62) : 0)); mark = [59, 64]; }
  else if (kind === "contextual_anomaly") { each((v, i) => 2.2 * Math.sin((2 * Math.PI * i) / 24) + 0.28 * v); x[66] = 1.5; mark = [65, 67]; }
  else if (kind === "seasonal_cycle") each((v, i) => 1.8 * Math.sin((2 * Math.PI * i) / 12) + 0.4 * v);
  return { values: x, mark };
}
function sketches() {
  for (const node of document.querySelectorAll("svg[data-sketch]")) {
    const { values, mark } = sketchOf(node.dataset.sketch);
    const box = node.viewBox.baseVal, pad = 4, n = values.length;
    const low = Math.min(...values), high = Math.max(...values);
    const x = (i) => pad + (i * (box.width - 2 * pad)) / (n - 1);
    const y = (value) => box.height - pad - ((value - low) / (high - low)) * (box.height - 2 * pad);
    node.textContent = "";
    if (mark) svg("rect", { class: "band", x: x(mark[0] - 0.5), y: 0, width: x(mark[1] + 0.5) - x(mark[0] - 0.5), height: box.height }, node);
    svg("path", { class: "spark-line", d: "M" + values.map((value, i) => x(i).toFixed(1) + "," + y(value).toFixed(1)).join("L") }, node);
  }
}

function copyButtons() {
  for (const button of document.querySelectorAll("button[data-copy]")) {
    button.addEventListener("click", async () => {
      const node = $(button.dataset.copy);
      try {
        await navigator.clipboard.writeText(node.textContent);
        button.textContent = "Copied";
      } catch (error) {                          /* no clipboard here: the text is selected, ready to be copied by hand */
        const range = document.createRange();
        range.selectNodeContents(node);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
        button.textContent = "Selected";
      }
      setTimeout(() => { button.textContent = "Copy"; }, 1600);
    });
  }
}

async function start() {
  $("values").addEventListener("input", () => { forget(); showCount(); });
  $("file").addEventListener("change", (event) => { readFile(event.target.files[0]); event.target.value = ""; });
  $("column").addEventListener("change", (event) => { if (state.table) { useColumn(Number(event.target.value)); run(); } });
  $("run").addEventListener("click", run);
  $("run-again").addEventListener("click", run);
  $("stop").addEventListener("click", stop);
  $("toast-stop").addEventListener("click", stop);
  window.addEventListener("pagehide", () => { if (live) navigator.sendBeacon("api/stop/" + live.ticket); });
  $("explain").addEventListener("click", () => {
    const brief = $("options").classList.toggle("brief");
    $("explain").setAttribute("aria-expanded", String(!brief));
    $("explain").textContent = brief ? "What these do" : "Show less";
  });
  /* on a narrow screen the links at the top are a menu that opens on demand */
  const menu = $("menu"), wide = window.matchMedia("(min-width: 761px)");
  const fit = () => { menu.open = wide.matches; };
  wide.addEventListener("change", fit);
  fit();
  document.addEventListener("click", (event) => { if (!wide.matches && menu.open && !menu.contains(event.target)) menu.open = false; });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape" && !wide.matches) menu.open = false; });
  $("download").addEventListener("click", download);
  $("save-events").addEventListener("click", saveEvents);
  $("save-scores").addEventListener("click", saveScores);
  $("save-chart").addEventListener("click", saveChart);
  $("adjusted").addEventListener("change", draw);
  $("panels-all").addEventListener("click", () => {
    const types = ORDER.filter((name) => state.result.probabilities[name]);
    state.open = types.some((name) => !isOpen(name)) ? Object.fromEntries(types.map((name) => [name, true])) : {};
    draw();
  });
  for (const input of document.querySelectorAll('input[name="events"], input[name="gate"], #deseasonalize, #contextual')) input.addEventListener("change", () => { showCode(); showAgain(); });
  copyButtons();
  sketches();

  const drop = $("drop");
  for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); });
  for (const name of ["dragleave", "drop"]) drop.addEventListener(name, () => drop.classList.remove("over"));
  drop.addEventListener("drop", (event) => { event.preventDefault(); readFile(event.dataTransfer.files[0]); });
  /* a file dropped beside the box must not replace the page */
  for (const name of ["dragover", "drop"]) window.addEventListener(name, (event) => event.preventDefault());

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
    if (response.ok) state.info = Object.assign(state.info, await response.json());
  } catch (error) { /* the page works without the examples */ }
  $("limits").textContent = state.info.min_points + " to " + whole.format(state.info.max_points);
  if (state.info.version) { $("version").textContent = "v" + state.info.version; $("version").hidden = false; }
  const examples = state.info.examples || [];
  examples.forEach(exampleCard);
  $("examples-block").hidden = !examples.length;
  showCount();
  /* A link can carry the choices: ?example=2&events=cnn_bilstm&gate=balanced&contextual=1&seasonality=0&at=385 */
  const query = new URLSearchParams(location.search);
  for (const name of ["events", "gate"]) if (query.get(name)) choose(name, query.get(name));
  if (query.get("contextual") === "1") $("contextual").checked = true;
  if (query.get("seasonality") === "0") $("deseasonalize").checked = false;
  showCode();
  const asked = query.get("example");
  if (asked !== null && /^\d+$/.test(asked) && Number(asked) >= 1 && Number(asked) <= examples.length) {
    await loadExample(Number(asked) - 1);
    if (/^\d+$/.test(query.get("at") || "")) point(Number(query.get("at")));
  }
}

start();
