"use strict";
/* Page of the ts-detection demo. Everything that comes from the user or the server is written with textContent. */

/* The words of the page. The page in another language loads a table of its words before this file; what the table
   does not hold is said in English. A word that depends on numbers or names is a function of them in the table. */
const TR = document.documentElement.lang === "tr";
const WORDS = window.TEXTS || null;
const LOCALE = TR ? "tr-TR" : "en-US";
function t(key, english, ...parts) {
  const own = WORDS ? WORDS[key] : undefined;
  return own === undefined || own === null ? english : typeof own === "function" ? own(...parts) : own;
}
/* A table of words: the English ones, replaced by those of the page's language where it has them. */
function words(key, english) { return Object.assign(english, (WORDS && WORDS[key]) || {}); }

const NAMES = words("names", {
  point_anomaly: "Point anomaly", collective_anomaly: "Collective anomaly", mean_shift: "Mean shift",
  variance_shift: "Variance shift", trend_shift: "Trend shift", contextual_anomaly: "Contextual anomaly",
  stationary: "Stationary", deterministic_trend: "Deterministic trend", stochastic_trend: "Stochastic trend",
  volatility: "Volatility",
});
/* The colour of an event type follows the type, in this fixed order. */
const ORDER = ["point_anomaly", "collective_anomaly", "mean_shift", "variance_shift", "trend_shift", "contextual_anomaly"];
const SOURCES = words("sources", { unet: "the U-Net segmentation network", cnn_bilstm: "the CNN–BiLSTM models" });
/* Files of these kinds are read by the server; every other file is read here as text. */
const SERVER_FILES = ["xlsx", "xls", "parquet", "npz", "npy"];
const KINDS = t("kinds", "Use CSV, TXT, XLSX, XLS, Parquet or NPZ.");
const SVG = "http://www.w3.org/2000/svg";
const state = {
  info: { min_points: 50, max_points: 10000, max_upload: 5000000, examples: [] },
  values: [], result: null, asked: null, table: null, note: "", tableNote: "", hover: null,
  example: null,      // the example the values came from, as long as they are unchanged
  open: {},           // score panels that the visitor opened or folded by hand
  peaks: {},          // highest score of every event type in the result
  span: null,         // the time steps the chart shows, [first, last]; null when it shows the whole series
  fine: null,         // the same before rounding, so that many small steps of zooming add up
  held: false,        // the readout was put where it is with the keyboard, a tap or the table: it stays, and goes into the link
};
const LEAST = 12;     // the chart never shows fewer time steps than this
const coarse = window.matchMedia("(pointer: coarse)");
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
/* Numbers are written the way the language of the page writes them: 1,234.5 in English, 1.234,5 in Turkish. What is
   downloaded (CSV, JSON) and what is drawn keeps the plain form. */
const whole = new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 0 });
function mark(text) { return TR ? text.replace(".", ",") : text; }
function fixed(value, digits) { return mark(value.toFixed(digits)); }
function number(value, digits) {
  if (!Number.isFinite(value)) return "–";
  const size = Math.abs(value);
  if (size !== 0 && (size >= 1e6 || size < 1e-3)) return mark(value.toExponential(2)).replace("-", "−");
  return new Intl.NumberFormat(LOCALE, { maximumFractionDigits: digits === undefined ? 3 : digits }).format(value).replace("-", "−");
}
function plural(count, word) { return count + " " + (count === 1 ? word : word.endsWith("y") ? word.slice(0, -1) + "ies" : word + "s"); }
function listed(parts) { return parts.length < 2 ? parts.join("") : parts.slice(0, -1).join(", ") + t("and", " and ") + parts[parts.length - 1]; }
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
const READINGS = words("readings", {
  comma: "Commas were read as decimal commas.",
  "comma and points": "Commas were read as decimal commas and points as marks between thousands: 1.234,5 is 1234.5.",
  thousands: "Commas were read as marks between thousands: 1,234.5 is 1234.5.",
});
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
      columns.push({ name: name || t("column.n", "column " + (j + 1), j + 1), values: numbers, skipped: cells.length - numbers.length });
  });
  return columns.length ? columns : null;
}

function notNumbers(bad) {
  return t("not.numbers", plural(bad.length, "entry") + (bad.length === 1 ? " is not a number" : " are not numbers") + ", for example “" + bad[0].slice(0, 20) + "”.",
    bad.length, bad[0].slice(0, 20));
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
    problem = t("series.range", "The series has " + whole.format(count) + " values; this page accepts " + low + " to " + whole.format(high) + ".", count, low, high);
  }
  return { values: parsed.values, problem, kind, reading: parsed.reading, bad: parsed.bad };
}

function showCount() {
  const { values, reading, bad, kind } = current();
  let text = t("no.values", "No values yet.");
  if (values.length) {
    let low = Infinity, high = -Infinity;
    for (const value of values) { if (value < low) low = value; if (value > high) high = value; }
    text = t("values.range", whole.format(values.length) + " values, from " + number(low) + " to " + number(high) + ".", values.length, low, high);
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
    const fits = count >= low && count <= high;
    if (count) offer(t("skip", "Skip " + (one ? "it" : "them") + (fits ? " and analyze" : ""), one, fits), () => keep(values,
      t("skipped.note", plural(bad.length, "entry") + " that " + (one ? "was not a number was" : "were not numbers were") + " skipped; the time steps count the values that are left.", bad.length)));
  } else if (kind === "long") {
    text = t("too.many", whole.format(count) + " values: " + whole.format(count - high) + " more than this page takes.", count, count - high);
    offer(t("first.n", "Analyze the first " + whole.format(high), high),
      () => keep(values.slice(0, high), t("first.note", "These are the first " + whole.format(high) + " of " + whole.format(count) + " values.", high, count)));
    offer(t("last.n", "Analyze the last " + whole.format(high), high),
      () => keep(values.slice(-high), t("last.note", "These are the last " + whole.format(high) + " of " + whole.format(count) + " values; time step 0 is the first of them.", high, count)));
  } else if (kind === "short" && count) {
    text = t("too.few", plural(count, "value") + ": this page needs at least " + low + ".", count, low);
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

/* The name of an example, from its label. The server sends the English name; the page in another language builds its
   own from the base type, the event types and the cycles. */
function nameOf(example) {
  const truth = example.truth;
  return t("series.name", example.name || NAMES[truth.base] || truth.base, truth.base, truth.events, truth.seasonal_periods);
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
  html("span", "example-title", nameOf(example), card);
  const parts = [];
  if (truth.base === "stationary") parts.push(carries ? t("stationary.base", "stationary base") : t("no.event.no.cycle", "no event, no cycle"));
  if (truth.seasonal_periods.length) parts.push(t("cycle.of", "cycle of " + listed(truth.seasonal_periods.map(String)) + " steps", truth.seasonal_periods));
  if (parts.length) html("span", "example-sub", parts.join(" · "), card);
  html("span", "example-sub", t("n.points", whole.format(example.length) + " points", example.length), card);
  card.title = t("example.title", "Example " + (example.id + 1) + ": the true labels of the series", example.id + 1);
  card.addEventListener("click", () => loadExample(example.id));
  spark(line, example.preview);
}

async function loadExample(id) {
  setStatus(t("loading.example", "Loading the example…"));
  try {
    const response = await fetch("api/examples/" + encodeURIComponent(id));
    if (!response.ok) throw new Error(t("example.failed", "The example could not be loaded."));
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
  state.note = !column.skipped ? ""
    : t("cells.skipped", plural(column.skipped, "cell") + " that " + (column.skipped === 1 ? "is" : "are") + " not a number " + (column.skipped === 1 ? "was" : "were") + " skipped.", column.skipped);
  if (state.tableNote) state.note = (state.note + " " + state.tableNote).trim();
  setValues(column.values);
}

async function readFile(file) {
  if (!file) return;
  const kind = (/\.([A-Za-z0-9]+)$/.exec(file.name) || ["", ""])[1].toLowerCase();
  if (file.size > state.info.max_upload) { setStatus(t("file.large", "The file is larger than 5 MB."), true); return; }
  forget();
  $("file-name").textContent = file.name;
  $("file-name").hidden = false;
  try {
    let columns = null, note = "", prefer = "last";
    if (SERVER_FILES.includes(kind)) {
      setStatus(t("reading.file", "Reading the file…"));
      const response = await fetch("api/read?name=" + encodeURIComponent(file.name), {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof body.detail === "string" ? fromServer(body.detail) : t("file.failed.status", "The file could not be read (" + response.status + ").", response.status));
      columns = body.columns;
      prefer = body.prefer;
      note = [body.note ? fromServer(body.note) : "", body.more ? t("first.columns", "Only the first " + columns.length + " columns of numbers are offered.", columns.length) : ""].filter(Boolean).join(" ");
    } else {
      const text = await file.text();
      if (text.slice(0, 4000).includes("\u0000")) throw new Error(t("not.text", "This is not a text file.") + " " + KINDS);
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
    setStatus(error.message || t("file.failed", "The file could not be read."), true);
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
    return { main: t("wait.line", "Waiting in line"), sub: where.ahead > 0 ? t("wait.ahead", where.ahead + " series ahead of yours", where.ahead) : t("wait.next", "Yours is next") };
  }
  if (where.stage === "starting") return { main: t("wait.networks", "Loading the networks"), sub: "" };
  const plan = [];
  if (asked.deseasonalize) plan.push("seasonality");
  plan.push("networks", "gate");
  if (asked.events === "cnn_bilstm") plan.push("event_models");
  if (asked.contextual) plan.push("contextual");
  const at = plan.indexOf(where.stage);
  if (at < 0) return null;
  const part = where.part ? t("part.of", " " + where.part[0] + " of " + where.part[1], where.part[0], where.part[1]) : "";
  const stages = {
    seasonality: t("stage.seasonality", "Seasonality step"), networks: "U-Net" + part, gate: t("stage.gate", "Stationarity gate"),
    event_models: t("stage.models", "CNN–BiLSTM model") + part, contextual: t("stage.contextual", "Contextual anomalies"),
  };
  return {
    main: t("step.of", "Step " + (at + 1) + " of " + plan.length + ": " + stages[where.stage], at + 1, plan.length, stages[where.stage]),
    sub: where.stage !== "seasonality" ? ""
      : seconds < 30 ? t("wait.cycle", "Looking for a repeating cycle; most of the wait is here")
        : t("wait.long", "A long series with a strong cycle can take a minute; Stop ends it"),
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
    setStatus(problem + (choices ? " " + t("see.notice", "What can be done is under the series.") : ""), true);
    if (choices) $("notice").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  if (live) { const old = live; live = null; old.stopped = true; old.controller.abort(); fetch("api/stop/" + old.ticket, { method: "POST", keepalive: true }).catch(() => {}); }
  const mine = ++asking;
  const here = live = { ticket: ticket(), controller: new AbortController(), stopped: false };
  const button = $("run");
  button.disabled = true;
  button.classList.add("busy");
  button.textContent = t("analyzing", "Analyzing");
  $("stop").hidden = false;
  for (const id of ["verdict", "result"]) $(id).classList.add("stale");
  const long = values.length > 2000;
  setStatus(long ? t("long.wait", "A long series usually takes 5 to 30 seconds; one with a strong cycle can take a minute.") : "");
  /* the wait is shown wherever the page is scrolled to: the step, the seconds that have passed, and a way out */
  const started = performance.now();
  const points = t("n.points", whole.format(values.length) + " points", values.length);
  $("toast-text").textContent = t("analyzing.n", "Analyzing " + points, values.length);
  $("toast-sub").textContent = long ? t("usually", "Usually 5 to 30 seconds") : "";
  $("toast-time").textContent = "";
  const waiting = setTimeout(() => { $("toast").hidden = false; }, 400);
  const clock = setInterval(() => { $("toast-time").textContent = Math.round((performance.now() - started) / 1000) + t("seconds.short", " s"); }, 250);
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
    if (!response.ok) throw new Error(typeof body.detail === "string" ? fromServer(body.detail) : t("request.failed.status", "The request failed (" + response.status + ").", response.status));
    const first = !state.result;
    state.values = values;
    state.result = body;
    state.asked = asked;
    state.hover = null;
    state.held = false;
    state.span = state.fine = null;
    state.open = {};
    $("adjusted").checked = false;
    freshRating();
    render();
    showAgain();
    link();
    setStatus(response.headers.get("X-Answer") === "kept"
      ? t("kept.answer", "This example was analysed earlier, in " + number(body.seconds, 1) + " s; its answer was kept.", body.seconds)
      : t("done.in", "Done in " + number(body.seconds, 1) + " s.", body.seconds));
    const top = $("verdict");
    top.classList.remove("fresh");
    void top.offsetWidth;
    top.classList.add("fresh");
    if (first || top.getBoundingClientRect().top < 0 || top.getBoundingClientRect().top > window.innerHeight * 0.6)
      top.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    if (mine === asking) {
      if (here.stopped) setStatus(t("stopped", "Stopped: the series was not analysed."));
      else setStatus(error.message || t("request.failed", "The request failed."), true);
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
      button.textContent = t("analyze", "Analyze");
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
  const notes = [], lower = (name) => (NAMES[name] || name).toLocaleLowerCase(LOCALE);
  const steps = (periods) => listed(periods.map(String)) + " steps";
  if (truth.base !== r.base)
    notes.push(t("diff.base", "Base type: the label says " + lower(truth.base) + ", the detector says " + lower(r.base) + (r.gate_fired ? " (set by the gate)" : "") + ".", truth.base, r.base, r.gate_fired));
  const missed = ORDER.filter((name) => truth.events.includes(name) && !counts[name]);
  const extra = ORDER.filter((name) => counts[name] && !truth.events.includes(name));
  if (missed.length) notes.push(t("diff.missed", "In the label but not found: " + listed(missed.map(lower)) + ".", missed));
  if (extra.length) notes.push(t("diff.extra", "Found but not in the label: " + listed(extra.map((name) => plural(counts[name], lower(name)))) + ".", extra, counts));
  const had = truth.seasonal_periods, got = r.seasonal_periods;
  if (!state.asked.deseasonalize) {
    if (had.length) notes.push(t("diff.cycle.off", "The label has a seasonal cycle of " + steps(had) + "; it was not looked for, because the seasonality step is off.", had));
  } else {
    const lost = had.filter((period) => !got.includes(period)), added = got.filter((period) => !had.includes(period));
    if (lost.length) notes.push(t("diff.cycle.lost", "Seasonal cycle in the label but not found: " + steps(lost) + ".", lost));
    if (added.length) notes.push(t("diff.cycle.added", "Seasonal cycle found but not in the label: " + steps(added) + ".", added));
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
  const name = t("series.name", r.name || (r.stationary ? "Stationary" : "Not stationary"), r.base, Object.keys(counts), r.seasonal_periods);
  const title = $("decision");
  title.textContent = name;
  title.classList.toggle("long", name.length > 26);
  title.classList.toggle("longer", name.length > 52);
  $("decision-badge").hidden = r.stationary;
  let reason;
  if (r.gate_fired && r.stationary)
    reason = t("why.gate", "The stationarity gate scored " + number(r.gate_score, 2) + ", at or above its threshold of " + number(r.gate_threshold, 2) + ".", r.gate_score, r.gate_threshold);
  else if (r.stationary) reason = t("why.stationary", "Stationary base type, no event and no seasonal cycle.");
  else {
    const carried = ORDER.filter((key) => counts[key]).map((key) => plural(counts[key], NAMES[key].toLowerCase()));
    if (r.seasonal_periods.length) carried.unshift(cycles(r.seasonal_periods));
    if (r.base === "stationary")
      reason = t("why.carries", "The base type is stationary, but the series carries " + listed(carried) + ". Such a series is named by what it carries, not by its base.", counts, r.seasonal_periods);
    else reason = t("why.base", "The base type is " + NAMES[r.base].toLowerCase() + (carried.length ? ", and the series carries " + listed(carried) : "") + ".", r.base, counts, r.seasonal_periods);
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
  if (!r.events.length) html("span", "none", r.gate_fired ? t("none.gate", "None reported: the gate answered") : t("none.found", "None found"), found);
  const cycle = $("cycle");
  cycle.textContent = r.seasonal_periods.length ? t("every.steps", listed(r.seasonal_periods.map((period) => "every " + period + " steps")).replace("e", "E"), r.seasonal_periods)
    : state.asked.deseasonalize ? t("none.found", "None found") : t("cycle.off", "Not looked for: the seasonality step is off");
  cycle.classList.toggle("none", !r.seasonal_periods.length);

  /* an example comes with the label it was generated with: say whether the answer agrees with it */
  const example = state.asked.example;
  $("label-row").hidden = !example;
  if (example) {
    const notes = differences(example.truth, r, counts), cell = $("label");
    cell.textContent = "";
    html("span", "label-name", nameOf(example), cell);
    html("span", "agreement" + (notes.length ? " differs" : ""), notes.length ? t("differs", "Detector differs") : t("agrees", "Detector agrees"), cell);
    html("p", "label-note", notes.length ? notes.join(" ") : t("same.as.label", "Same base type, event types and seasonal cycle as the label."), cell);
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
    html("span", "bar-value", fixed(p, 2), row);
  }
  $("base-note").textContent = r.gate_fired ? t("base.note.gate", "Set by the stationarity gate. The bars are the probabilities from the U-Nets.") : t("base.note", "Probabilities from the U-Nets.");

  /* what each step did */
  const stepOn = state.asked.deseasonalize, periods = r.seasonal_periods;
  if (!stepOn) step("step-season", t("off", "Switched off"), "muted");
  else if (periods.length) step("step-season", t("cycle.out", (periods.length === 1 ? "Cycle of " + periods[0] : "Cycles of " + listed(periods.map(String))) + " steps taken out", periods));
  else step("step-season", t("no.cycle", "No cycle found"));

  if (r.gate_threshold === null) step("step-gate", t("off", "Switched off"), "muted");
  else if (r.gate_fired) step("step-gate", t("gate.fired", "Score " + fixed(r.gate_score, 2) + ", at or above " + number(r.gate_threshold, 2) + ": stationary, no events", r.gate_score, r.gate_threshold), "decided");
  else step("step-gate", t("gate.passed", "Score " + fixed(r.gate_score, 2) + ", below " + number(r.gate_threshold, 2) + ": the networks decide", r.gate_score, r.gate_threshold));

  if (r.gate_fired) step("step-base", t("base.gate", "Stationary, set by the gate"), "muted");
  else step("step-base", NAMES[r.base] + " (" + fixed(r.base_probabilities[r.base], 2) + ")");

  const kinds = ORDER.filter((name) => counts[name]).map((name) => t("n.of", plural(counts[name], NAMES[name].toLowerCase()), counts[name], name));
  const from = r.event_source === "cnn_bilstm" ? "CNN–BiLSTM" : "U-Net";
  if (kinds.length) step("step-events", kinds.join(", ") + (r.gate_fired ? "" : " · " + from));
  else if (r.gate_fired) step("step-events", t("events.gate", "Not reported: the gate answered"), "muted");
  else step("step-events", t("no.event", "No event found") + " · " + from);

  $("adjusted-field").hidden = !r.adjusted;
  $("chart-sub").textContent = t("chart.sub", whole.format(r.length) + " points. Shaded spans are the detected events."
    + (r.seasonal_periods.length ? " " + cycles(r.seasonal_periods, true) + " found and taken out before the networks read the series." : ""), r.length, r.seasonal_periods);
  $("chart-note").textContent = t("chart.note", "Each panel is one event type: its score at every time step, from 0 to 1, from " + (SOURCES[r.event_source] || SOURCES.unet)
    + ". The dashed line is the threshold a score must reach to count as an event. A panel whose score stays under half of its threshold is folded to one row; the names above the chart open and fold the panels."
    + " Move the pointer over the chart, or focus it and use the arrow keys, to read the value and all the scores at a time step."
    + " To look closer, drag across the chart, pinch it with two fingers, or hold Ctrl and turn the wheel; a double click or the 0 key brings the whole series back."
    + " The strip above the chart is the whole series: the frame on it is the part that is shown, and it can be dragged.", SOURCES[r.event_source] || SOURCES.unet);
  $("copy-link").hidden = !state.asked.example;
  showTip();
  showRate();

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
  $("chart").setAttribute("aria-label", t("chart.label", "Line chart of the series with " + plural(r.events.length, "detected event") + ". The events are listed in the table below.", r.events.length));

  const body = $("events-table").querySelector("tbody");
  body.textContent = "";
  for (const event of r.events) {
    const row = html("tr", null, null, body);
    row.tabIndex = 0;
    const go = () => { $("view").scrollIntoView({ behavior: "smooth", block: "start" }); showEvent(event); };
    row.addEventListener("click", go);
    row.addEventListener("keydown", (pressed) => { if (pressed.key === "Enter" || pressed.key === " ") { pressed.preventDefault(); go(); } });
    const cell = html("td", null, null, row);
    const label = html("span", "type-cell c-" + event.type, null, cell);
    html("i", null, null, label);
    html("span", null, NAMES[event.type] || event.type, label);
    html("td", "num", whole.format(event.start), row);
    html("td", "num", whole.format(event.end), row);
    html("td", "num", whole.format(event.location), row);
    html("td", "num", fixed(event.score, 3), row);
  }
  $("table-note").textContent = r.events.length
    ? t("table.note", "Time steps count from 0. Start and end bound the event; the end is not part of it. Choose a row to see the event on the chart, close up when the series is long.")
    : t("table.empty", "No events to list.");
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
  if (size >= 10000) return new Intl.NumberFormat(LOCALE, { notation: "compact", maximumFractionDigits: 1 }).format(value).replace("-", "−");
  if (step < 1e-3 && value !== 0) return value.toExponential(1).replace("-", "−");
  const digits = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  return value.toLocaleString(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace("-", "−");
}
/* Points to draw for a long stretch of a series: the lowest and the highest value of every pixel column, in time
   order. `first` and `last` bound the stretch; left out, it is the whole series. */
function thin(values, width, first, last) {
  const start = first === undefined ? 0 : first, n = (last === undefined ? values.length - 1 : last) - start + 1;
  const out = [];
  if (n <= 2 * width) {
    for (let i = start; i < start + n; i++) out.push([i, values[i]]);
    return out;
  }
  const per = n / width;
  for (let column = 0; column < width; column++) {
    const from = start + Math.floor(column * per), to = Math.min(start + n, start + Math.floor((column + 1) * per));
    if (to <= from) continue;
    let lo = from, hi = from;
    for (let i = from + 1; i < to; i++) { if (values[i] < values[lo]) lo = i; if (values[i] > values[hi]) hi = i; }
    if (lo === hi) out.push([lo, values[lo]]);
    else if (lo < hi) out.push([lo, values[lo]], [hi, values[hi]]);
    else out.push([hi, values[hi]], [lo, values[lo]]);
  }
  return out;
}

/* ---------- the part of the series that the chart shows ---------- */

function shown() { return state.span || [0, Math.max(0, state.values.length - 1)]; }
/* The same before rounding: a pinch or a wheel changes it by less than a time step at a time. */
function exact() {
  const fine = state.fine;
  return state.span && fine && Math.round(fine[0]) === state.span[0] && Math.round(fine[1]) === state.span[1] ? fine : shown();
}

/* Show time steps a to b. What does not fit is brought back: at least LEAST steps, at most the whole series, and
   never past its ends. */
function show(a, b) {
  const last = state.values.length - 1;
  if (!state.result || last < 1) return;
  const size = Math.min(last, Math.max(Math.min(last, LEAST - 1), b - a));
  const from = Math.max(0, Math.min(last - size, (a + b) / 2 - size / 2));
  const steps = Math.round(size), first = Math.min(last - steps, Math.round(from));
  const next = steps >= last ? null : [first, first + steps];
  state.fine = next ? [from, from + size] : null;
  if ((next === null && state.span === null) || (next && state.span && next[0] === state.span[0] && next[1] === state.span[1])) return;
  state.span = next;
  draw();
  link();
}

/* Show `factor` times as many time steps as now; the step `at` keeps its place on the screen. Left out, that step is
   the one the readout is at, or the middle. */
function zoomBy(factor, at) {
  const [a, b] = exact(), size = b - a;
  const anchor = at !== undefined ? Math.max(a, Math.min(b, at)) : state.hover !== null && state.hover >= a && state.hover <= b ? state.hover : (a + b) / 2;
  const next = Math.max(Math.min(state.values.length - 1, LEAST - 1), size * factor);
  const from = anchor - (size > 0 ? (anchor - a) / size : 0.5) * next;
  show(from, from + next);
}

/* An event of the table, on the chart: the readout goes to its location; in a long series the chart moves close to it. */
function showEvent(event) {
  const last = state.values.length - 1, around = Math.max(60, 4 * (event.end - event.start));
  const from = Math.min(event.start, event.location - around), to = Math.max(event.end - 1, event.location + around);
  state.held = true;
  state.hover = Math.max(0, Math.min(last, event.location));
  if (to - from < 0.6 * last) show(from, to);
  point(state.hover);
  link();
}

/* The buttons beside the chart and the line that says which part is shown. */
function controls() {
  const n = state.values.length, [a, b] = shown();
  $("zoom-in").disabled = b - a <= Math.min(n - 1, LEAST - 1);
  $("zoom-out").disabled = $("zoom-reset").disabled = !state.span;
  $("zoom-range").textContent = state.span
    ? t("range.shown", "Time steps " + whole.format(a) + "–" + whole.format(b) + " (" + whole.format(b - a + 1) + " of " + whole.format(n) + " points)", a, b, b - a + 1, n)
    : coarse.matches ? t("hint.pinch", "Pinch the chart, or drag an end of the strip, to look closer.") : t("hint.drag", "Drag across the chart, or drag an end of the strip, to look closer.");
}

/* The strip above the chart: the whole series, the events as marks along its foot, and a frame around the part that
   the chart shows. The frame can be moved, and its ends can be dragged. */
let strip = null;
function drawStrip() {
  const box = $("overview"), r = state.result;
  if (!r) { box.textContent = ""; strip = null; return; }
  const series = $("adjusted").checked && r.adjusted ? r.adjusted : state.values;
  const n = series.length, width = Math.max(200, Math.floor(box.clientWidth)), height = Math.max(32, Math.floor(box.clientHeight));
  if (!strip || strip.series !== series || strip.result !== r || strip.width !== width || strip.height !== height) {
    box.textContent = "";
    const edge = 7, top = 6, foot = 8;
    const x = (i) => edge + (n > 1 ? (i * (width - 2 * edge)) / (n - 1) : 0);
    let low = Infinity, high = -Infinity;
    for (const value of series) { if (value < low) low = value; if (value > high) high = value; }
    const y = (value) => height - foot - ((value - low) / (high - low || 1)) * (height - top - foot);
    const root = svg("svg", { viewBox: "0 0 " + width + " " + height, width, height, preserveAspectRatio: "none" }, box);
    const lit = svg("rect", { class: "strip-lit", y: 0, height }, root);
    for (const event of r.events) {
      const left = x(event.start), size = Math.max(3, x(event.end - 1) - left);
      svg("rect", { class: "strip-mark c-" + event.type, x: Math.min(width - edge - size, left - (size === 3 ? 1.5 : 0)), y: height - 5, width: size, height: 3, rx: 1.5 }, root);
    }
    svg("path", { class: "strip-line", d: "M" + thin(series, width - 2 * edge).map(([i, value]) => x(i).toFixed(1) + "," + y(value).toFixed(1)).join("L") }, root);
    const before = svg("rect", { class: "strip-shade", x: 0, y: 0, height }, root), after = svg("rect", { class: "strip-shade", y: 0, height }, root);
    const frame = svg("rect", { class: "strip-frame", y: 1, height: height - 2, rx: 6 }, root);
    const grips = [0, 1].map(() => svg("rect", { class: "strip-grip", y: height / 2 - 9, width: 5, height: 18, rx: 2.5 }, root));
    strip = { series, result: r, width, height, n, edge, x, root, lit, before, after, frame, grips };
  }
  const [a, b] = shown(), left = strip.x(a), right = strip.x(b);
  strip.lit.setAttribute("x", left); strip.lit.setAttribute("width", Math.max(0, right - left));
  strip.before.setAttribute("width", Math.max(0, left));
  strip.after.setAttribute("x", right); strip.after.setAttribute("width", Math.max(0, strip.width - right));
  strip.frame.setAttribute("x", left); strip.frame.setAttribute("width", Math.max(1, right - left));
  strip.grips[0].setAttribute("x", left - 2.5); strip.grips[1].setAttribute("x", right - 2.5);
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
  const [a, b] = shown();
  const every = ORDER.filter((name) => r.probabilities[name]);
  const lanes = every.filter(isOpen), folded = every.filter((name) => !isOpen(name));
  for (const chip of $("panel-chips").children) chip.setAttribute("aria-pressed", String(isOpen(chip.dataset.name)));
  const all = $("panels-all");
  all.hidden = !folded.length && !every.some(isQuiet);
  all.textContent = folded.length ? t("open.all", "Open all") : t("fold.quiet", "Fold the quiet ones");
  const width = Math.max(260, Math.floor(box.clientWidth));
  const narrow = width < 496;
  const margin = { left: narrow ? 44 : 54, right: narrow ? 10 : 12, top: 24, bottom: 36 };
  /* an event type has a panel of its own: a heading line, then the plot of its score */
  const laneHead = 24, laneHeight = 84, laneGap = 26, gap = 44;
  const plotWidth = width - margin.left - margin.right;
  const rowHeight = narrow ? 42 : 26, rowGap = 6;       /* a folded panel: one row under the last time axis */
  let mainHeight = 230;
  const card = $("chart-card");
  if (card.classList.contains("full")) {
    /* on the whole screen the series takes the height that the panels leave; when they leave too little, it takes
       the screen and the panels are reached by scrolling */
    const room = card.clientHeight - box.offsetTop - 16 - margin.top - margin.bottom;
    const under = (lanes.length ? gap + lanes.length * (laneHead + laneHeight + laneGap) - laneGap : 0)
      + (folded.length ? 24 + folded.length * (rowHeight + rowGap) - rowGap + 6 : 0);
    mainHeight = room - under >= 220 ? Math.min(640, room - under) : Math.max(150, Math.min(320, room));
  }
  const mainBottom = margin.top + mainHeight;
  const lanesTop = mainBottom + gap;
  const bottom = lanes.length ? lanesTop + lanes.length * (laneHead + laneHeight + laneGap) - laneGap : mainBottom;
  const rowsTop = bottom + margin.bottom + 24;
  const height = folded.length ? rowsTop + folded.length * (rowHeight + rowGap) - rowGap + 6 : bottom + margin.bottom;
  const x = (i) => margin.left + (b > a ? ((i - a) * plotWidth) / (b - a) : plotWidth / 2);
  const half = b > a ? plotWidth / (b - a) / 2 : 0;

  /* the value axis fits the part that is shown */
  let low = Infinity, high = -Infinity;
  for (let i = a; i <= b; i++) { const value = series[i]; if (value < low) low = value; if (value > high) high = value; }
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
  const xTicks = ticks(a, b, Math.max(5, Math.floor(plotWidth / 110)));
  for (const edge of lanes.length ? [mainBottom, bottom] : [mainBottom]) {      /* under the series and under the last panel */
    for (const value of xTicks.values) {
      if (value !== Math.round(value)) continue;
      svg("line", { class: "axis", x1: x(value), x2: x(value), y1: edge, y2: edge + 4 }, root);
      svg("text", { class: "tick", x: x(value), y: edge + 17, "text-anchor": "middle" }, root).textContent = whole.format(value);
    }
  }
  svg("text", { class: "tick", x: width - margin.right, y: bottom + margin.bottom - 3, "text-anchor": "end" }, root).textContent = t("axis.time", "time step");

  /* detected events: a span over the series, a solid marker at its top, a dot on a point anomaly */
  const spans = r.events.filter((event) => event.end - 1 >= a && event.start <= b).map((event) => {
    let left = x(event.start) - half, right = x(event.end - 1) + half;
    if (right - left < 4) { const middle = (left + right) / 2; left = middle - 2; right = middle + 2; }
    left = Math.max(margin.left, left); right = Math.min(width - margin.right, right);
    return { event, left, right };
  }).filter((span) => span.right > span.left);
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

  const line = thin(series, plotWidth, a, b).map(([i, value]) => x(i).toFixed(1) + "," + y(value).toFixed(1)).join("L");
  svg("path", { class: b - a + 1 > 2 * plotWidth ? "series dense" : "series", d: "M" + line }, root);
  for (const span of spans) {
    const at = span.event.location;
    if (span.event.type !== "point_anomaly" || at < a || at > b) continue;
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
    for (const value of [0, 0.5, 1]) svg("text", { class: "tick", x: margin.left - 8, y: scale(value) + 4, "text-anchor": "end" }, group).textContent = mark(String(value));
    const points = thin(p, plotWidth, a, b).map(([i, value]) => x(i).toFixed(1) + "," + scale(value).toFixed(1));
    svg("path", { class: "wash", d: "M" + x(a).toFixed(1) + "," + base + "L" + points.join("L") + "L" + x(b).toFixed(1) + "," + base + "Z" }, group);
    svg("line", { class: "axis", x1: margin.left, x2: width - margin.right, y1: base, y2: base }, group);
    const threshold = r.thresholds[name];
    if (threshold !== null && threshold !== undefined) {
      svg("line", { class: "threshold", x1: margin.left, x2: width - margin.right, y1: scale(threshold), y2: scale(threshold) }, group);
      svg("line", { class: "threshold", x1: width - margin.right - 102, x2: width - margin.right - 82, y1: top + 9, y2: top + 9 }, group);
      svg("text", { class: "lane-note", x: width - margin.right, y: top + 13, "text-anchor": "end" }, group).textContent = t("threshold.at", "threshold " + fixed(threshold, 2), threshold);
    } else {
      svg("text", { class: "lane-note", x: width - margin.right, y: top + 13, "text-anchor": "end" }, group).textContent = t("no.threshold", "no fixed threshold");
    }
    svg("path", { class: "trace", d: "M" + points.join("L") }, group);
    marks.push({ p, scale, dot: svg("circle", { class: "lane-dot", r: 4, visibility: "hidden" }, group) });
  });

  /* the folded panels: the name of the type and how high its score went */
  if (folded.length) {
    svg("text", { class: "tick quiet-head", x: margin.left, y: rowsTop - 9 }, root).textContent =
      narrow || !folded.every(isQuiet) ? t("folded.short", "Folded panels. Choose a row to open it.")
        : t("folded.long", "Folded panels: the score stays under half of the threshold. Choose a row to open it.");
    folded.forEach((name, k) => {
      const top = rowsTop + k * (rowHeight + rowGap), found = state.peaks[name], limit = r.thresholds[name];
      const group = svg("g", { class: "quiet-row c-" + name }, root);
      svg("rect", { class: "lane-bg", x: margin.left, y: top, width: plotWidth, height: rowHeight, rx: 6 }, group);
      svg("rect", { class: "swatch", x: margin.left + 10, y: top + 8, width: 10, height: 10, rx: 3 }, group);
      svg("text", { class: "quiet-name", x: margin.left + 27, y: top + 17 }, group).textContent = NAMES[name] || name;
      const note = t("peak", "highest score " + fixed(found.value, 2) + " at step " + whole.format(found.at)
        + (limit === null || limit === undefined ? "" : " · threshold " + fixed(limit, 2)), found.value, found.at, limit === undefined ? null : limit);
      svg("text", narrow ? { class: "lane-note", x: margin.left + 27, y: top + 33 }
        : { class: "lane-note", x: width - margin.right - 10, y: top + 17, "text-anchor": "end" }, group).textContent = note;
      group.addEventListener("click", () => { state.open[name] = true; draw(); });
    });
  }

  /* hover layer: the readout, and the stretch that is being chosen to look closer at */
  const brush = svg("rect", { class: "brush", y: margin.top, height: bottom - margin.top, visibility: "hidden" }, root);
  const cross = svg("line", { class: "cross", y1: margin.top, y2: bottom, visibility: "hidden" }, root);
  const cursor = svg("circle", { class: "cursor", r: 4, visibility: "hidden" }, root);
  const reach = Math.min(half, 8);
  svg("rect", { class: "hit", x: margin.left - reach, y: margin.top, width: plotWidth + 2 * reach, height: bottom - margin.top }, root);
  const tip = html("div", "tooltip", null, box);
  tip.hidden = true;
  view = { n, a, b, x, y, series, every, marks, width, height, margin, plotWidth, bottom, brush, cross, cursor, tip, root };
  controls();
  drawStrip();
  if (state.hover !== null && state.hover >= a && state.hover <= b) point(state.hover);      /* outside, it comes back with its part of the series */
}

/* Show the crosshair and the readout at time step i; null hides them. A step outside the part that is shown brings
   the chart to it. */
function point(i) {
  if (!view) return;
  const { n, a, b, x, y, series, every, marks, width, cross, cursor, tip, root } = view;
  const r = state.result;
  if (i === null || !Number.isFinite(i)) {
    state.hover = null;
    state.held = false;
    cross.setAttribute("visibility", "hidden"); cursor.setAttribute("visibility", "hidden"); tip.hidden = true;
    for (const mark of marks) mark.dot.setAttribute("visibility", "hidden");
    link();
    return;
  }
  i = Math.max(0, Math.min(n - 1, Math.round(i)));
  state.hover = i;
  if (i < a || i > b) {
    const from = i < a ? i : i - (b - a);
    show(from, from + (b - a));          /* draws the chart again, with the readout */
    return;
  }
  cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
  cursor.setAttribute("cx", x(i)); cursor.setAttribute("cy", y(series[i])); cursor.setAttribute("visibility", "visible");
  for (const mark of marks) {
    mark.dot.setAttribute("cx", x(i)); mark.dot.setAttribute("cy", mark.scale(mark.p[i])); mark.dot.setAttribute("visibility", "visible");
  }

  tip.textContent = "";
  html("div", "tip-head", t("time.step", "Time step " + whole.format(i), i), tip);
  const value = html("div", "tip-row", null, tip);
  html("i", "key", null, value);
  html("strong", null, number(series[i], 4), value);
  html("span", null, t("value", "value"), value);
  const brief = width < 496;             /* a narrow chart: only the types that have a score here, so that the readout hides little */
  for (const name of every) {            /* every type, also those whose panel is folded */
    const inside = r.events.find((event) => event.type === name && event.start <= i && i < event.end);
    if (brief && !inside && r.probabilities[name][i] < 0.005) continue;
    const row = html("div", "tip-row c-" + name + (inside ? " inside" : ""), null, tip);
    html("i", "key", null, row);
    html("strong", null, fixed(r.probabilities[name][i], 2), row);
    html("span", null, (NAMES[name] || name) + (!inside ? "" : brief ? t("tip.event", " · event")
      : t("tip.event.at", " · event " + whole.format(inside.start) + "–" + whole.format(inside.end - 1), inside.start, inside.end - 1)), row);
  }
  tip.hidden = false;
  const frame = root.getBoundingClientRect(), at = (x(i) * frame.width) / width;
  tip.style.top = "8px";
  tip.style.left = "0px";                 /* measured where it has room, then put beside the time step, inside the chart */
  const size = tip.offsetWidth, left = at + 14 + size <= frame.width ? at + 14 : at - 14 - size;
  tip.style.left = Math.max(0, Math.min(frame.width - size, left)) + "px";
  link();
}

/* ---------- zooming and moving with the pointer ---------- */

/* The time step under a place on the screen. It is a fraction, and it can lie outside the part that is shown. */
function stepAt(clientX) {
  const frame = view.root.getBoundingClientRect();
  const position = ((clientX - frame.left) / frame.width) * view.width;
  return view.a + ((position - view.margin.left) / view.plotWidth) * (view.b - view.a);
}
function overPlot(event) {
  const frame = view.root.getBoundingClientRect(), scale = view.width / frame.width;
  const px = (event.clientX - frame.left) * scale, py = (event.clientY - frame.top) * scale;
  return px >= view.margin.left - 8 && px <= view.width - view.margin.right + 8 && py >= view.margin.top - 4 && py <= view.bottom + 4;
}
/* Time steps per pixel of the screen, in the part that is shown. */
function perPixel() {
  const frame = view.root.getBoundingClientRect();
  return (view.b - view.a) / ((view.plotWidth * frame.width) / view.width);
}

/* On the chart. A mouse reads the chart as it moves, chooses a stretch to look closer at when it is dragged, and
   moves the part that is shown when it is dragged with Shift. A finger reads the chart, or moves the part that is
   shown once the chart is zoomed in; two fingers zoom. Sliding up or down scrolls the page as everywhere else. */
function chartGestures(box) {
  const down = new Map();       // the pointers that are on the chart
  let act = null, tap = null, waiting = 0, touched = -1e9;
  const later = (job) => { cancelAnimationFrame(waiting); waiting = requestAnimationFrame(job); };
  const begin = (moved) => {
    const [first, second] = [...down.values()];
    if (!view || !first) { act = null; return; }
    if (second) {
      act = { kind: "pinch", apart: Math.max(24, Math.hypot(first.x - second.x, first.y - second.y)), at: stepAt((first.x + second.x) / 2), size: view.b - view.a };
    } else {
      const kind = first.mouse ? (first.shift && state.span ? "pan" : "brush") : state.span ? "pan" : "read";
      act = { kind, mouse: first.mouse, x: first.x, y: first.y, at: stepAt(first.x), span: exact(), per: perPixel(), moved: !!moved };
    }
  };
  const choose = (from, to) => {            /* the stretch between two time steps, as it is being chosen */
    const lo = Math.max(view.a, Math.min(from, to)), hi = Math.min(view.b, Math.max(from, to));
    view.brush.setAttribute("x", view.x(lo));
    view.brush.setAttribute("width", Math.max(0, view.x(hi) - view.x(lo)));
    view.brush.setAttribute("visibility", "visible");
    $("zoom-range").textContent = t("release", "Release to show time steps " + whole.format(Math.floor(lo)) + "–" + whole.format(Math.ceil(hi)) + ".", Math.floor(lo), Math.ceil(hi));
    return [Math.floor(lo), Math.ceil(hi)];
  };

  box.addEventListener("pointerdown", (event) => {
    if (!view || !overPlot(event) || (event.pointerType === "mouse" && event.button !== 0)) return;
    if (down.size >= 2) return;
    down.set(event.pointerId, { x: event.clientX, y: event.clientY, mouse: event.pointerType === "mouse", shift: event.shiftKey });
    try { box.setPointerCapture(event.pointerId); } catch (error) { /* the pointer is already gone */ }
    begin(down.size > 1);
  });
  box.addEventListener("pointermove", (event) => {
    if (!view) return;
    const mine = down.get(event.pointerId);
    if (!mine) {                               /* nothing is pressed: a mouse reads the chart as it passes */
      if (event.pointerType !== "mouse" || down.size) return;
      if (overPlot(event)) { state.held = false; point(Math.round(stepAt(event.clientX))); }
      else if (state.hover !== null && !state.held) point(null);
      return;
    }
    mine.x = event.clientX; mine.y = event.clientY;
    if (!act) return;
    if (act.kind === "pinch") {
      const [first, second] = [...down.values()];
      if (!second) return;
      const from = act, apart = Math.max(24, Math.hypot(first.x - second.x, first.y - second.y)), middle = (first.x + second.x) / 2;
      later(() => {
        if (!view) return;
        const frame = view.root.getBoundingClientRect(), size = from.size * (from.apart / apart);
        const share = (((middle - frame.left) / frame.width) * view.width - view.margin.left) / view.plotWidth;
        show(from.at - share * size, from.at + (1 - share) * size);
      });
      return;
    }
    const moved = event.clientX - act.x;
    if (Math.abs(moved) > 4 || Math.abs(event.clientY - act.y) > 4) act.moved = true;
    if (!act.moved) return;
    if (act.kind === "brush") { if (state.hover !== null) point(null); choose(act.at, stepAt(event.clientX)); }
    else if (act.kind === "pan") { const span = act.span, shift = moved * act.per; later(() => show(span[0] - shift, span[1] - shift)); }
    else { state.held = true; point(Math.round(stepAt(event.clientX))); }
  });
  const end = (event) => {
    if (!down.delete(event.pointerId)) return;
    const was = act;
    act = null;
    if (event.pointerType !== "mouse") touched = performance.now();
    if (!view || !was) return;
    if (was.kind === "pinch") { begin(true); return; }          /* the finger that stays goes on moving the chart */
    if (was.kind === "brush") {
      view.brush.setAttribute("visibility", "hidden");
      const far = Math.abs(event.clientX - was.x) >= 6 && event.type === "pointerup";
      if (was.moved && far) { const [lo, hi] = choose(was.at, stepAt(event.clientX)); view.brush.setAttribute("visibility", "hidden"); show(lo, hi); }
      controls();
      return;
    }
    if (was.moved || was.mouse || event.type !== "pointerup") return;
    const now = performance.now();              /* a tap reads the chart; two quick taps zoom in, or bring the whole series back */
    if (tap && now - tap.time < 320 && Math.abs(tap.x - event.clientX) < 30) {
      tap = null;
      if (state.span) show(0, state.values.length - 1); else zoomBy(1 / 3, was.at);
    } else {
      tap = { time: now, x: event.clientX };
      state.held = true;
      point(Math.round(was.at));
    }
  };
  box.addEventListener("pointerup", end);
  box.addEventListener("pointercancel", end);
  box.addEventListener("pointerleave", (event) => {
    if (event.pointerType === "mouse" && !down.size && !state.held && document.activeElement !== box) point(null);
  });
  box.addEventListener("dblclick", (event) => {
    if (!view || !overPlot(event) || performance.now() - touched < 800) return;      /* two taps of a finger were answered above */
    if (state.span) show(0, state.values.length - 1); else zoomBy(1 / 4, stepAt(event.clientX));
  });
  /* The wheel scrolls the page, as it does everywhere. With Ctrl (or a pinch on a touchpad) it zooms; sideways it
     moves the part that is shown. */
  box.addEventListener("wheel", (event) => {
    if (!view || !overPlot(event)) return;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1;
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      zoomBy(Math.pow(2, Math.max(-60, Math.min(60, event.deltaY * unit)) * 0.01), stepAt(event.clientX));
    } else if (state.span && Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
      event.preventDefault();
      const [a, b] = exact(), shift = event.deltaX * unit * perPixel();
      show(a + shift, b + shift);
    }
  }, { passive: false });
  /* Safari tells of a pinch on a touchpad in its own way. Fingers on a screen are followed above. */
  let pinched = null;
  box.addEventListener("gesturestart", (event) => {
    if (!view || down.size || !overPlot(event)) return;
    event.preventDefault();
    const [a, b] = exact();
    pinched = { size: b - a, at: stepAt(event.clientX), share: (stepAt(event.clientX) - a) / (b - a || 1) };
  });
  box.addEventListener("gesturechange", (event) => {
    if (!pinched || !(event.scale > 0)) return;
    event.preventDefault();
    const size = pinched.size / event.scale, from = pinched.at - pinched.share * size;
    later(() => show(from, from + size));
  });
  box.addEventListener("gestureend", () => { pinched = null; });

  box.addEventListener("keydown", (event) => {
    if (!view || event.ctrlKey || event.metaKey || event.altKey) return;
    const zooms = { "+": 0.5, "=": 0.5, "-": 2, "_": 2 };
    if (event.key in zooms) { event.preventDefault(); zoomBy(zooms[event.key]); return; }
    if (event.key === "0") { event.preventDefault(); show(0, view.n - 1); return; }
    if (event.key === "Escape") { point(null); return; }
    const big = Math.max(1, Math.round((view.b - view.a + 1) / 20)), at = state.hover === null ? view.a : state.hover;
    const moves = { ArrowLeft: at - (event.shiftKey ? big : 1), ArrowRight: at + (event.shiftKey ? big : 1), Home: 0, End: view.n - 1 };
    if (!(event.key in moves)) return;
    event.preventDefault();
    state.held = true;
    point(moves[event.key]);
  });
  box.addEventListener("focus", () => { if (view && state.hover === null && box.matches(":focus-visible")) { state.held = true; point(view.a); } });
  box.addEventListener("blur", () => { if (!state.held) point(null); });
}

/* On the strip. An end of the frame is dragged to show more or less, the frame itself to show another part; a drag
   anywhere else draws a new frame, and a click there brings the frame to that place. */
function stripGestures(box) {
  let act = null, waiting = 0;
  const later = (job) => { cancelAnimationFrame(waiting); waiting = requestAnimationFrame(job); };
  const place = (clientX) => {
    const frame = strip.root.getBoundingClientRect();
    return ((clientX - frame.left) / frame.width) * strip.width;
  };
  const step = (clientX) => ((place(clientX) - strip.edge) / (strip.width - 2 * strip.edge)) * (strip.n - 1);
  box.addEventListener("pointerdown", (event) => {
    if (!strip || act || (event.pointerType === "mouse" && event.button !== 0)) return;
    const [a, b] = shown(), at = place(event.clientX), left = strip.x(a), right = strip.x(b);
    /* an end is taken from a little outside the frame and, inside it, from no more than a third of its width:
       the middle of a narrow frame still moves it */
    const reach = event.pointerType === "mouse" ? 9 : 22, inner = Math.min(reach, (right - left) / 3);
    const kind = at >= left - reach && at <= left + inner ? "first" : at >= right - inner && at <= right + reach ? "last"
      : state.span && at > left && at < right ? "move" : "new";
    act = { kind, id: event.pointerId, x: event.clientX, at: step(event.clientX), span: [a, b], moved: false };
    try { box.setPointerCapture(event.pointerId); } catch (error) { /* the pointer is already gone */ }
    box.classList.add("held");
  });
  box.addEventListener("pointermove", (event) => {
    if (!strip || !act || act.id !== event.pointerId) return;
    if (Math.abs(event.clientX - act.x) > 3) act.moved = true;
    if (!act.moved) return;
    const from = act, now = step(event.clientX), least = Math.min(strip.n - 1, LEAST - 1), last = strip.n - 1;
    later(() => {
      const [a, b] = from.span, by = now - from.at;
      if (from.kind === "first") show(Math.max(0, Math.min(b - least, a + by)), b);
      else if (from.kind === "last") show(a, Math.min(last, Math.max(a + least, b + by)));
      else if (from.kind === "move") show(a + by, b + by);
      else show(Math.max(0, Math.min(from.at, now)), Math.min(last, Math.max(from.at, now)));
    });
  });
  const end = (event) => {
    if (!act || act.id !== event.pointerId) return;
    const was = act;
    act = null;
    box.classList.remove("held");
    if (strip && !was.moved && was.kind === "new" && state.span && event.type === "pointerup") {
      const half = (state.span[1] - state.span[0]) / 2;
      show(was.at - half, was.at + half);
    }
  };
  box.addEventListener("pointerup", end);
  box.addEventListener("pointercancel", end);
}

/* ---------- the chart on the whole screen ---------- */

/* The card of the chart is laid over the page. On a phone or a tablet the browser is also asked for its full screen,
   and to turn it sideways; where it will not, the card over the page is what is left, and that is enough. */
function expand(on) {
  const card = $("chart-card"), button = $("expand");
  if (card.classList.contains("full") === on) return;
  card.classList.toggle("full", on);
  document.documentElement.classList.toggle("locked", on);
  $("expand-text").textContent = on ? t("close", "Close") : t("full.screen", "Full screen");
  for (const part of document.querySelectorAll(".top, .foot, main > *, #result > *")) {
    if (!part.contains(card)) part.inert = on;       /* the page under the card is not reached with the keyboard */
  }
  if (on) {
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-modal", "true");
    card.scrollTop = 0;
    if (coarse.matches && card.requestFullscreen) {
      try {
        Promise.resolve(card.requestFullscreen()).then(() => {
          if (screen.orientation && screen.orientation.lock) return screen.orientation.lock("landscape");
        }).catch(() => {});
      } catch (error) { /* the card over the page is enough */ }
    }
  } else {
    card.removeAttribute("role");
    card.removeAttribute("aria-modal");
    if (document.fullscreenElement && document.exitFullscreen) Promise.resolve(document.exitFullscreen()).catch(() => {});
    card.scrollIntoView({ block: "nearest" });
  }
  draw();
  button.focus({ preventScroll: true });
}

/* ---------- the link to what the page shows ---------- */

/* The address that brings a visitor to what is on the page now: the example, the options, and on the chart of an
   example the part that is shown and the place of the readout. A series that a visitor brought is not kept anywhere,
   so the address of such a page carries the options only. */
function address() {
  const query = new URLSearchParams(), now = chosen(), example = state.example;
  if (example) query.set("example", String(example.id + 1));
  if (now.events !== "unet") query.set("events", now.events);
  if (now.gate !== "default") query.set("gate", now.gate);
  if (now.contextual) query.set("contextual", "1");
  if (!now.deseasonalize) query.set("seasonality", "0");
  if (example && state.result && state.asked && state.asked.example === example) {
    if (state.span) { query.set("from", String(state.span[0])); query.set("to", String(state.span[1])); }
    if (state.held && state.hover !== null) query.set("at", String(state.hover));
  }
  const text = query.toString();
  return location.pathname + (text ? "?" + text : "");
}
let linking = 0;
function writeLink() {
  clearTimeout(linking);
  const next = address();
  if (next === location.pathname + location.search) return;
  try { history.replaceState(null, "", next); } catch (error) { /* the address stays as it was */ }
  otherLanguage();
}
/* The link to the page in the other language keeps what this address carries: the example, the options, the part shown. */
function otherLanguage() {
  const node = $("lang");
  if (node) node.href = (TR ? "./" : "tr") + location.search;
}
function link() {            /* a moment later: a drag changes the page many times a second */
  clearTimeout(linking);
  linking = setTimeout(writeLink, 250);
}
async function shareLink() {
  const button = $("copy-link"), label = button.dataset.label;
  writeLink();
  const url = location.origin + address();
  const say = (text) => { button.textContent = text; setTimeout(() => { button.textContent = label; }, 1800); };
  if (button.dataset.share) {
    try { await navigator.share({ title: "ts-detection", url }); } catch (error) { /* closed without sharing */ }
    return;
  }
  try { await navigator.clipboard.writeText(url); say(t("copied", "Copied")); }
  catch (error) { say(t("in.address.bar", "It is in the address bar")); }
}

/* ---------- the tip for a phone that is held upright ---------- */

function recall(name) { try { return localStorage.getItem("ts-detection." + name); } catch (error) { return null; } }
function remember(name, value) { try { localStorage.setItem("ts-detection." + name, value); } catch (error) { /* a browser that keeps nothing */ } }
function showTip() { $("turn").hidden = !state.result || recall("turn") === "seen"; }

/* ---------- the rating of a result and of the page ---------- */

/* Two rows of five stars. A star that is chosen is sent at once; what was wrong, a note and, only with the visitor's
   tick, the series go with the Send button. The server stores nothing about the visitor with them. The mark of a result
   and the mark of the page are two ratings: every result has its own, the page has one that a later mark replaces. */
const STAR = "M12 2.8l2.83 5.74 6.33.92-4.58 4.47 1.08 6.31L12 17.26l-5.66 2.98 1.08-6.31L2.84 9.46l6.33-.92z";
const marks = {};         // the rows of stars: the group, the word beside it, the words of the five stars, the star that is chosen
let rating = null;        // the name of the rating of the result on the page, made once for every result

function light(kind, preview) {
  const row = marks[kind], upTo = preview || row.value;
  [...row.box.children].forEach((star, k) => {
    star.classList.toggle("lit", k < upTo);
    star.setAttribute("aria-checked", String(k + 1 === row.value));
    star.tabIndex = k + 1 === (row.value || 1) ? 0 : -1;
  });
  row.word.textContent = upTo ? row.words[upTo - 1] : "";
}

function starRow(kind, words) {
  const box = $("rate-" + kind), row = marks[kind] = { box, word: $("rate-" + kind + "-word"), words, value: 0 };
  for (let k = 1; k <= 5; k++) {
    const star = html("button", null, null, box);
    star.type = "button";
    star.setAttribute("role", "radio");
    star.setAttribute("aria-label", t("rate.star", k + " of 5: " + words[k - 1], k, words[k - 1]));
    svg("path", { d: STAR }, svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, star));
    star.addEventListener("click", () => rated(kind, k));
    star.addEventListener("pointerenter", (event) => { if (event.pointerType === "mouse") light(kind, k); });
  }
  box.addEventListener("pointerleave", () => light(kind));
  box.addEventListener("keydown", (event) => {
    const moves = { ArrowRight: row.value + 1, ArrowUp: row.value + 1, ArrowLeft: row.value - 1, ArrowDown: row.value - 1, Home: 1, End: 5 };
    if (!(event.key in moves)) return;
    event.preventDefault();
    rated(kind, Math.max(1, Math.min(5, moves[event.key])));
  });
  light(kind);
}

function rated(kind, value) {
  marks[kind].value = value;
  light(kind);
  marks[kind].box.children[value - 1].focus({ preventScroll: true });
  if (kind === "result") {          // a note and the series can go with any mark; what was wrong is asked at three stars or fewer
    $("rate-more").hidden = false;
    $("rate-parts").hidden = value > 3;
  }
  if (kind === "site") sendRating(false, true); else sendRating(false);
}

/* A new result: its rating starts empty. The stars of the page stay as the visitor left them. */
function freshRating() {
  rating = { id: ticket() };
  if (!marks.result) return;
  marks.result.value = 0;
  light("result");
  $("rate-more").hidden = true;
  for (const input of document.querySelectorAll('input[name="wrong"]')) input.checked = false;
  $("rate-note").value = "";
  $("rate-series").checked = false;
  $("rate-status").textContent = "";
  $("rate-status").classList.remove("error");
}

/* The result is rated on a series that the visitor brought: the answer to an example is known. The page is rated once;
   a visitor who did so on an earlier visit is not asked again. */
function showRate() {
  const own = !state.asked.example, asked = recall("rated") === "1" && !marks.site.value;
  $("rate-result-row").hidden = !own;
  $("rate-site-row").hidden = asked;
  $("rate").hidden = !state.info.ratings || (!own && asked);
}

/* The name of the rating of the page: made once in this browser and kept there, so that a visitor who marks the page
   again changes their mark and does not add a second one. It is not sent with the rating of a result. */
function pageRating() {
  let name = recall("rating");
  if (!name || !/^[A-Za-z0-9-]{16,64}$/.test(name)) { name = ticket(); remember("rating", name); }
  return name;
}

async function sendRating(all, ofPage) {
  const r = state.result, was = state.asked, status = $("rate-status");
  if (!r || !was || !rating) return;
  const result = ofPage || was.example ? null : marks.result.value || null, site = ofPage ? marks.site.value || null : null;
  if (!result && !site) return;
  const low = result !== null && result <= 3, found = {};
  for (const event of r.events) found[event.type] = (found[event.type] || 0) + 1;
  const body = {
    id: ofPage ? pageRating() : rating.id, result, site, lang: TR ? "tr" : "en",
    wrong: low ? [...document.querySelectorAll('input[name="wrong"]:checked')].map((input) => input.value) : [],
    note: result !== null ? $("rate-note").value.slice(0, 500) : "",
    answer: {
      length: r.length, example: was.example ? was.example.id : null, deseasonalize: was.deseasonalize, gate: was.gate, events: was.events,
      contextual: was.contextual, base: r.base, stationary: r.stationary, found, seasonal_periods: r.seasonal_periods,
      gate_fired: r.gate_fired, gate_score: r.gate_score, seconds: r.seconds,
    },
    values: result !== null && $("rate-series").checked ? state.values : null,
  };
  status.classList.remove("error");
  status.textContent = t("rate.saving", "Saving…");
  try {
    const response = await fetch("api/rate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!response.ok) {
      const said = await response.json().catch(() => ({}));
      throw new Error(typeof said.detail === "string" ? fromServer(said.detail) : t("rate.failed", "The request failed (" + response.status + ").", response.status));
    }
    if (site) remember("rated", "1");
    status.textContent = !all ? t("rate.saved", "Saved. Thank you.")
      : body.values ? t("rate.sent.series", "Sent with your series. Thank you.") : t("rate.sent", "Sent. Thank you.");
  } catch (error) {
    status.classList.add("error");
    status.textContent = t("rate.lost", "The rating was not saved. " + error.message, error.message);
  }
}

/* What the server says when it refuses a request, in the words of the page. */
function fromServer(text) {
  const table = (WORDS && WORDS.server) || [];
  for (const [pattern, say] of table) {
    const found = pattern.exec(text);
    if (found) return typeof say === "function" ? say(found) : say;
  }
  return text;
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
      if (["hit", "brush", "cross", "cursor", "lane-dot"].some((name) => node.classList.contains(name))) { to[k].setAttribute("data-drop", ""); return; }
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
    const after = $("adjusted").checked && !!r.adjusted;
    text($("decision").textContent, { x: pad, y: 30, "font-size": 17, "font-weight": 650, fill: colour("--text-primary") });
    text(t("picture.range", (state.span ? "time steps " + whole.format(state.span[0]) + "–" + whole.format(state.span[1]) + " of " : "") + whole.format(r.length) + " points"
      + (after ? ", after the seasonality step" : ""), state.span, r.length, after), { x: width - pad, y: 30, "text-anchor": "end" });
    const body = svg("g", { transform: "translate(" + pad + "," + head + ")" }, out);
    while (copy.firstChild) body.appendChild(copy.firstChild);
    const gate = r.gate_threshold === null ? "gate off" : "gate threshold " + number(r.gate_threshold, 2);
    text(t("picture.foot", "ts-detection" + (state.info.version ? " " + state.info.version : "") + " · events from " + (SOURCES[r.event_source] || SOURCES.unet) + " · " + gate
      + (state.asked.deseasonalize ? "" : " · seasonality step off"), state.info.version, SOURCES[r.event_source] || SOURCES.unet, r.gate_threshold, state.asked.deseasonalize),
      { x: pad, y: height - 13, "font-size": 11 });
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
    'x = np.loadtxt("series.csv")          # ' + t("code.comment", "your series, one value per line"),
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
        button.textContent = t("copied", "Copied");
      } catch (error) {                          /* no clipboard here: the text is selected, ready to be copied by hand */
        const range = document.createRange();
        range.selectNodeContents(node);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
        button.textContent = t("selected", "Selected");
      }
      setTimeout(() => { button.textContent = t("copy", "Copy"); }, 1600);
    });
  }
}

async function start() {
  $("values").addEventListener("input", () => { forget(); showCount(); link(); });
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
    $("explain").textContent = brief ? t("what.these.do", "What these do") : t("show.less", "Show less");
  });
  /* on a narrow screen the links at the top are a menu that opens on demand */
  const menu = $("menu"), wide = window.matchMedia("(min-width: 761px)");
  const fit = () => { menu.open = wide.matches; };
  wide.addEventListener("change", fit);
  fit();
  document.addEventListener("click", (event) => { if (!wide.matches && menu.open && !menu.contains(event.target)) menu.open = false; });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!wide.matches) menu.open = false;
    expand(false);
  });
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
  for (const input of document.querySelectorAll('input[name="events"], input[name="gate"], #deseasonalize, #contextual')) input.addEventListener("change", () => { showCode(); showAgain(); link(); });
  copyButtons();
  sketches();
  starRow("result", [t("rate.result.1", "Wrong"), t("rate.result.2", "Mostly wrong"), t("rate.result.3", "Partly right"), t("rate.result.4", "Mostly right"), t("rate.result.5", "Right")]);
  starRow("site", [t("rate.site.1", "Poor"), t("rate.site.2", "Weak"), t("rate.site.3", "Fine"), t("rate.site.4", "Good"), t("rate.site.5", "Excellent")]);
  $("rate-send").addEventListener("click", () => sendRating(true));

  const drop = $("drop");
  for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); });
  for (const name of ["dragleave", "drop"]) drop.addEventListener(name, () => drop.classList.remove("over"));
  drop.addEventListener("drop", (event) => { event.preventDefault(); readFile(event.dataTransfer.files[0]); });
  /* a file dropped beside the box must not replace the page */
  for (const name of ["dragover", "drop"]) window.addEventListener(name, (event) => event.preventDefault());

  /* the chart: what is shown of the series, the whole screen, the link, the tip for a phone held upright */
  const box = $("chart");
  chartGestures(box);
  stripGestures($("overview"));
  $("zoom-in").addEventListener("click", () => zoomBy(0.5));
  $("zoom-out").addEventListener("click", () => zoomBy(2));
  $("zoom-reset").addEventListener("click", () => show(0, state.values.length - 1));
  $("expand").addEventListener("click", () => expand(!$("chart-card").classList.contains("full")));
  document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) expand(false); });
  const sharing = coarse.matches && typeof navigator.share === "function";
  $("copy-link").dataset.label = $("copy-link").textContent = sharing ? t("share.link", "Share link") : t("copy.link", "Copy link");
  if (sharing) $("copy-link").dataset.share = "1";
  $("copy-link").addEventListener("click", shareLink);
  $("turn-hide").addEventListener("click", () => { remember("turn", "seen"); showTip(); });
  window.matchMedia("(orientation: landscape)").addEventListener("change", (event) => {
    if (event.matches && coarse.matches && state.result) { remember("turn", "seen"); showTip(); }     /* the phone was turned: the tip has done its work */
  });
  let frame = 0;
  const again = new ResizeObserver(() => { cancelAnimationFrame(frame); frame = requestAnimationFrame(draw); });
  again.observe(box);
  again.observe($("overview"));
  /* over the whole screen the chart also follows the height of the window */
  window.addEventListener("resize", () => {
    if ($("chart-card").classList.contains("full")) { cancelAnimationFrame(frame); frame = requestAnimationFrame(draw); }
  });

  try {
    const response = await fetch("api/info");
    if (response.ok) state.info = Object.assign(state.info, await response.json());
  } catch (error) { /* the page works without the examples */ }
  $("limits").textContent = t("limits", state.info.min_points + " to " + whole.format(state.info.max_points), state.info.min_points, state.info.max_points);
  if (state.info.version) { $("version").textContent = "v" + state.info.version; $("version").hidden = false; }
  const examples = state.info.examples || [];
  examples.forEach(exampleCard);
  $("examples-block").hidden = !examples.length;
  showCount();
  /* A link can carry the choices, and on an example the part of the chart and the place of the readout:
     ?example=2&events=cnn_bilstm&gate=balanced&contextual=1&seasonality=0&from=300&to=450&at=385 */
  const query = new URLSearchParams(location.search);
  for (const name of ["events", "gate"]) if (query.get(name)) choose(name, query.get(name));
  if (query.get("contextual") === "1") $("contextual").checked = true;
  if (query.get("seasonality") === "0") $("deseasonalize").checked = false;
  showCode();
  otherLanguage();
  const asked = query.get("example");
  if (asked !== null && /^\d+$/.test(asked) && Number(asked) >= 1 && Number(asked) <= examples.length) {
    await loadExample(Number(asked) - 1);
    const given = (name) => (/^\d+$/.test(query.get(name) || "") ? Number(query.get(name)) : null);
    if (state.result && given("from") !== null && given("to") !== null && given("to") > given("from")) show(given("from"), given("to"));
    if (state.result && given("at") !== null) { state.held = true; point(given("at")); }
  }
}

start();
