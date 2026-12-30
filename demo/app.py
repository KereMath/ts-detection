"""A web page for the detector: paste or upload one series and see what the system finds in it.

    pip install fastapi uvicorn                 # and openpyxl, xlrd, pyarrow for Excel and Parquet uploads
    python demo/app.py                          # http://127.0.0.1:8765
    python demo/app.py --host 0.0.0.0 --port 8080

Settings (environment variables):
    TSDETECT_DEMO_MAX_POINTS    longest series that is accepted (default 10000)
    TSDETECT_DEMO_THREADS       CPU threads of torch (default 4)
    TSDETECT_DEMO_DEVICE        "cpu" (default) or "cuda"
    TSDETECT_DEMO_RATE          requests per minute for one client (default 30)
    TSDETECT_DEMO_WAITING       requests that may wait for the networks at the same time (default 4)
    TSDETECT_DEMO_TRUST_PROXY   "1" behind a reverse proxy: the client address is read from X-Forwarded-For
    TSDETECT_DEMO_URL           public address of the page, such as https://www.example.org: it goes into the link
                                preview, and a visit to the same name without "www." is sent there
    TSDETECT_DEMO_WARM          "0": the answers of the example series are not computed when the page starts
    TSDETECT_DEMO_ANALYTICS     token of the site at Cloudflare Web Analytics: the page then counts its visits there
    TSDETECT_DEMO_INDEXNOW      key of the site for IndexNow: it is served at /<key>.txt, as that protocol asks
    TSDETECT_DEMO_RATINGS       a file: the ratings that visitors give are kept there (SQLite); with DATABASE_URL set to a
                                PostgreSQL address they are kept in that database. With neither the page asks for none
    TSDETECT_DEMO_RATINGS_KEY   a secret of 32 characters or more: who sends it reads the ratings at /api/ratings.
                                Not set: that address does not exist

One series is analysed at a time, the others wait in the order they came. A page that sends a ticket with its
series (header X-Ticket) can ask where the series stands (/api/progress/<ticket>) and can give it up
(/api/stop/<ticket>). The series are processed in memory; they are not stored and not logged.
The answers of the ten example series are kept, so an example is computed once; a visitor's own series never is.
The one exception is a series that its visitor sends with a rating (/api/rate): see ratings.py.
Text files are read in the browser. Excel, Parquet and NumPy files are read by read_file.py in a process of its own.
"""
import argparse
import hashlib
import hmac
import html
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

import tsdetect
from tsdetect.labels import BASE_TYPES, CONTEXTUAL, EVENT_TYPES

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples" / "examples.npz"
MIN_POINTS = 50
MAX_BODY = 2_000_000          # bytes of one request
MAX_UPLOAD = 5_000_000        # bytes of one uploaded file
READABLE = {".xlsx": "xlsx", ".xls": "xls", ".parquet": "parquet", ".npz": "npz", ".npy": "npy"}
READING = threading.Semaphore(2)      # files that are read at the same time
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# Sent with every answer that went out over HTTPS: for a year the browser asks for this name over HTTPS only. The other
# names of the domain are not included: they can belong to other servers, such as the one for mail.
HTTPS_ONLY = "max-age=31536000"
# What a link to the page shows where it is shared. These tags need the full address of the page, so they are written here.
PREVIEW = """<link rel="canonical" href="{address}{path}">
<link rel="alternate" hreflang="en" href="{address}/">
<link rel="alternate" hreflang="tr" href="{address}/tr">
<link rel="alternate" hreflang="x-default" href="{address}/">
<meta property="og:url" content="{address}{path}">
<meta property="og:locale" content="{locale}">
<meta property="og:locale:alternate" content="{other}">
<meta property="og:image" content="{address}/static/og.png">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{picture}">
<meta name="twitter:image" content="{address}/static/og.png">"""
# The page can count its visits with Cloudflare Web Analytics, which sets no cookies: TSDETECT_DEMO_ANALYTICS holds the token of
# the site there. Without it nothing comes from another site. With it, the script and the address it reports to are let in, for
# the page only. "spa" is off because the page rewrites its own address while the chart is moved, and the script would count
# each of these as a new view.
VISITS = ("""<script type="module" src="https://static.cloudflareinsights.com/beacon.min.js" """
          """data-cf-beacon='{{"token": "{token}", "spa": false}}'></script>""")
VISITS_POLICY = "; script-src 'self' https://static.cloudflareinsights.com; connect-src 'self' https://cloudflareinsights.com"
VISITS_NOTE = " Visits are counted with Cloudflare Web Analytics, which sets no cookies."
RATINGS_NOTE = " The one exception is a series that you choose to send with a rating; ratings are stored without your address."
# The page in two languages: the file, the address, and what the server writes into the page itself. Everything else that
# differs is in the two files and in static/tr.js.
PAGES = {
    "en": {"file": "index.html", "path": "/", "locale": "en_US", "other": "tr_TR", "visits": VISITS_NOTE, "ratings": RATINGS_NOTE,
           "picture": "A time series with a mean shift marked on it, under the line: What is in this time series?"},
    "tr": {"file": "index.tr.html", "path": "/tr", "locale": "tr_TR", "other": "en_US",
           "visits": " Ziyaretler, çerez kullanmayan Cloudflare Web Analytics ile sayılır.",
           "ratings": " Tek istisna, bir puanla birlikte göndermeyi seçtiğiniz seridir; puanlar adresiniz olmadan saklanır.",
           "picture": "Üzerinde ortalama kayması işaretli bir zaman serisi; altında İngilizce başlık: What is in this time series?",
           "description": "Zaman serilerinde anomalileri, değişim noktalarını ve durağanlığı bulan çevrimiçi bir dedektör: serinin taban tipini "
                          "söyler, nokta ve kolektif anomalileri, ortalama, varyans ve trend kaymalarını yerleriyle bulur, mevsimsel dönemi "
                          "bulur ve serinin durağan olup olmadığını söyler.",
           "featureList": ["Nokta ve kolektif anomali tespiti", "Değişim noktası tespiti: ortalama, varyans ve trend kaymaları",
                           "Mevsimsel dönem tespiti", "Durağanlık kararı", "Taban tipi: durağan, deterministik trend, stokastik trend, volatilite",
                           "CSV, TXT, Excel, Parquet ve NumPy dosyaları"]},
}
# What the page is, said to search engines as structured data (schema.org). It is a block of data, not a script that runs.
ABOUT = {
    "@context": "https://schema.org", "@type": "WebApplication", "name": "ts-detection",
    "description": "An online detector of anomalies, change points and stationarity in a time series: it names the base type of a "
                   "series, finds point and collective anomalies and mean, variance and trend shifts with their locations, "
                   "finds a seasonal cycle, and says whether the series is stationary.",
    "applicationCategory": "UtilitiesApplication", "operatingSystem": "Any", "browserRequirements": "Requires JavaScript",
    "isAccessibleForFree": True, "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
    "featureList": ["Point and collective anomaly detection", "Change point detection: mean, variance and trend shifts",
                    "Seasonal cycle detection", "Stationarity decision", "Base type: stationary, deterministic trend, stochastic trend, volatility",
                    "CSV, TXT, Excel, Parquet and NumPy files"],
    "sameAs": ["https://github.com/KereMath/ts-detection", "https://pypi.org/project/tsdetect/",
               "https://huggingface.co/keremath/ts-detection", "https://doi.org/10.5281/zenodo.25627752"],
    "citation": {"@type": "ScholarlyArticle", "url": "https://doi.org/10.3390/cmsf2026016024",
                 "name": "BeTiSe: A Comprehensive Benchmark Dataset for Univariate Time Series Stationarity and Structural Analysis"},
}


def setting(name, default):
    return int(os.environ.get("TSDETECT_DEMO_" + name, default))


def beside(name):
    """A module that lies beside this file, loaded from its path, so that the page starts from any directory."""
    spec = importlib.util.spec_from_file_location("tsdetect_demo_" + name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ratings = beside("ratings")
RATINGS = ratings.Store.from_environment()            # None: the page asks for no ratings


class Stopped(Exception):
    """The visitor gave the series up; the work on it ends at the next step."""


class Job:
    """One series on its way through the networks: where it stands, for the page that waits for it."""

    def __init__(self):
        self.stage = "waiting"
        self.part = None
        self.stopped = False


class Told(list):
    """Networks that are run one after another; `tell` hears which one is next."""

    def __init__(self, items, tell):
        super().__init__(items)
        self.tell = tell

    def __iter__(self):
        for k, item in enumerate(super().__iter__(), 1):
            self.tell(k, len(self))
            yield item


class Watched(tsdetect.Detector):
    """The detector, saying which step it has reached: the page shows the step, and a series that was given up
    stops there instead of holding the others back. The answers are those of `tsdetect.Detector`."""

    def __init__(self, tell, **options):
        super().__init__(**options)
        self.tell = tell
        self.unets = Told(self.unets, lambda k, n: tell("networks", (k, n)))
        self.gates = Told(self.gates, lambda k, n: tell("gate"))

    def deseasonalize(self, x, candidate_periods=None):
        self.tell("seasonality")
        return super().deseasonalize(x, candidate_periods)

    def event_models(self, names, x):
        out = {}
        for k, name in enumerate(names, 1):
            self.tell(*(("contextual",) if name == CONTEXTUAL else ("event_models", (k, len(names)))))
            out.update(super().event_models((name,), x))
        return out


def watch_fits(tell):
    """The seasonality step fits one model after another, and that is most of the wait for a long series. `tell`
    is called before every fit, so a series that was given up does not go through the rest of them."""
    from tsdetect import seasonality
    inner = seasonality._fit_arma_candidate
    if getattr(inner, "watched", False):
        return

    def fit(*arguments, **named):
        tell("seasonality")
        return inner(*arguments, **named)

    fit.watched = True
    seasonality._fit_arma_candidate = fit


class Models:
    """The detector, loaded once, and the line that lets one series through at a time, in the order they came."""

    def __init__(self):
        self.detector = None
        self.loading = threading.Lock()
        self.turn = threading.Condition()
        self.line = []                # the jobs that wait, the next one first
        self.busy = None              # the job whose series is being read
        self.jobs = {}                # ticket -> job, for the page that asks where its series stands

    def get(self):
        with self.loading:
            if self.detector is None:
                import torch
                torch.set_num_threads(setting("THREADS", 4))
                self.detector = Watched(self.reach, device=os.environ.get("TSDETECT_DEMO_DEVICE", "cpu"))
                watch_fits(self.reach)
            return self.detector

    def reach(self, stage, part=None):
        """The detector is at a new step: noted for the page; a series that was given up ends here."""
        job = self.busy
        if job is None:
            return
        if job.stopped:
            raise Stopped()
        job.stage, job.part = stage, part

    def where(self, ticket):
        """Where the series of a ticket stands: its step, or how many series are ahead of it."""
        with self.turn:
            job = self.jobs.get(ticket)
            if job is None:
                return {"stage": "unknown"}
            out = {"stage": job.stage}
            if job in self.line:
                out["ahead"] = self.line.index(job) + (self.busy is not None)
            if job.part:
                out["part"] = list(job.part)
            return out

    def stop(self, ticket):
        with self.turn:
            job = self.jobs.get(ticket)
            if job is not None:
                job.stopped = True
                self.turn.notify_all()

    def predict(self, values, ticket=None, **options):
        job = Job()
        with self.turn:
            if len(self.line) >= setting("WAITING", 4):
                raise HTTPException(503, "The demo is busy. Try again in a moment.")
            self.line.append(job)
            if ticket:
                self.jobs[ticket] = job
        try:
            with self.turn:
                while self.busy is not None or self.line[0] is not job:
                    if job.stopped:
                        raise Stopped()
                    self.turn.wait(1.0)
                if job.stopped:
                    raise Stopped()
                self.line.remove(job)
                self.busy = job
            try:
                job.stage = "starting"
                detector = self.get()
                started = time.perf_counter()
                result = detector.predict(values, **options)
                return detector, result, time.perf_counter() - started
            finally:
                with self.turn:
                    self.busy = None
                    self.turn.notify_all()
        finally:
            with self.turn:
                if job in self.line:
                    self.line.remove(job)
                    self.turn.notify_all()
                if ticket and self.jobs.get(ticket) is job:
                    del self.jobs[ticket]


class Limiter:
    """At most `rate` requests per minute for one client address."""

    def __init__(self):
        self.seen = {}
        self.lock = threading.Lock()

    def check(self, client, rate=None):
        rate, now = rate or setting("RATE", 30), time.monotonic()
        with self.lock:
            if len(self.seen) > 10_000:
                self.seen = {key: times for key, times in self.seen.items() if times and now - times[-1] < 60}
            times = self.seen.setdefault(client, deque())
            while times and now - times[0] >= 60:
                times.popleft()
            if len(times) >= rate:
                raise HTTPException(429, "Too many requests. Wait a minute and try again.")
            times.append(now)


class Answers:
    """The answers of the example series, kept as they were sent, so that an example is computed once for each
    set of choices. Only the examples: a series that a visitor brings is never kept."""

    def __init__(self):
        self.kept = {}
        self.known = None

    @staticmethod
    def digest(values):
        return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).digest()

    def key(self, values, query):
        """What an answer is kept under, or None when the values are not one of the examples."""
        if self.known is None:
            self.known = {self.digest(served(series)): j for j, series in enumerate(examples()[0])}
        number = self.known.get(self.digest(values))
        return None if number is None else (number, query.deseasonalize, query.gate, query.events, query.contextual)


MODELS = Models()
LIMITER = Limiter()
WATCHERS = Limiter()          # the questions of a page that waits for its series: small, and counted apart
TICKET = re.compile(r"[A-Za-z0-9-]{16,64}")
ANSWERS = Answers()


class Query(BaseModel):
    values: list[float]
    deseasonalize: bool = True
    gate: Literal["default", "balanced", "off"] = "default"
    events: Literal["unet", "cnn_bilstm"] = "unet"
    contextual: bool = False


class Answered(BaseModel):
    """What the answer that is rated said, as the page saw it."""
    length: int = Field(ge=0, le=10_000_000)
    example: int | None = Field(None, ge=0, le=1000)
    deseasonalize: bool = True
    gate: Literal["default", "balanced", "off"] = "default"
    events: Literal["unet", "cnn_bilstm"] = "unet"
    contextual: bool = False
    base: str = Field("", max_length=40)
    stationary: bool = False
    found: dict[str, int] = Field(default_factory=dict)           # event type -> how many of it
    seasonal_periods: list[int] = Field(default_factory=list, max_length=16)
    gate_fired: bool = False
    gate_score: float | None = None
    seconds: float | None = None


class Rating(BaseModel):
    """What a visitor says about one result. `id` is made by the page for that result: sent again, it replaces what it
    said before. `values` is the series, and it is there only when the visitor ticked the box that sends it."""
    id: str = Field(pattern=r"^[A-Za-z0-9-]{16,64}$")
    result: int | None = Field(None, ge=1, le=5)
    site: int | None = Field(None, ge=1, le=5)
    wrong: list[Literal["base", "extra_event", "missed_event", "place", "stationarity", "cycle"]] = Field(default_factory=list, max_length=6)
    note: str = Field("", max_length=500)
    lang: Literal["en", "tr"] = "en"
    answer: Answered | None = None
    values: list[float] | None = None


def client_of(request):
    if os.environ.get("TSDETECT_DEMO_TRUST_PROXY") == "1" and request.headers.get("x-forwarded-for"):
        return request.headers["x-forwarded-for"].split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def examples(cache=[]):
    """The example series of the repository and their true labels, read once; none when the file is not there."""
    if not cache:
        series, labels = [], []
        if EXAMPLES.is_file():
            with np.load(EXAMPLES) as data:
                labels = json.loads(str(data["info"]))
                series = [np.array(data[f"series_{j}"]) for j in range(len(labels))]
        cache.append((series, labels))
    return cache[0]


def served(series):
    """An example series as the page receives it: ten significant digits."""
    return [float(f"{v:.10g}") for v in series]


def cnn_thresholds():
    """Decision thresholds of the CNN-BiLSTM models, from the configuration files of their author."""
    root = Path(tsdetect.__file__).resolve().parent / "betise_event_models" / "weights"
    return {name: json.loads((root / name / "config.json").read_text(encoding="utf-8")).get("threshold")
            for name in EVENT_TYPES + (CONTEXTUAL,)}


def preview(series, columns=48):
    """A series as a few points between 0 and 1 for a thumbnail: the lowest and the highest value of every slice."""
    x = np.asarray(series, dtype=np.float64)
    low, high = float(x.min()), float(x.max())
    x = (x - low) / (high - low) if high > low else np.full(len(x), 0.5)
    out = []
    for part in np.array_split(x, min(columns, len(x))):
        a, b = int(part.argmin()), int(part.argmax())
        out += [part[min(a, b)], part[max(a, b)]]
    return rounded(out, 3)


def read_table(data, kind):
    """The numeric columns of an uploaded file, read by read_file.py in a process of its own."""
    if not READING.acquire(timeout=20):
        raise HTTPException(503, "The demo is busy. Try again in a moment.")
    try:
        command = [sys.executable, "-I", "-X", "utf8", str(HERE / "read_file.py"), kind, str(MIN_POINTS), str(setting("MAX_POINTS", 10000))]
        one_thread = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
        done = subprocess.run(command, input=data, capture_output=True, timeout=40, env={**os.environ, **one_thread})
        out = json.loads(done.stdout)
    except subprocess.TimeoutExpired:
        raise HTTPException(422, "The file took too long to read.") from None
    except ValueError:
        raise HTTPException(422, "The file could not be read.") from None
    finally:
        READING.release()
    if "error" in out:
        raise HTTPException(422, out["error"])
    return out


def rounded(array, digits):
    return np.round(np.asarray(array, dtype=np.float64), digits).tolist()


def series_name(base, event_types, seasonal_periods):
    """The name of a series: its base type and what it carries. A series that carries something on a
    stationary base is named by what it carries alone; "stationary" is kept for a stationary base with
    no event and no seasonal cycle."""
    carried = ["seasonal cycle"] if seasonal_periods else []
    carried += [name.replace("_", " ") for name in (*EVENT_TYPES, CONTEXTUAL) if name in event_types]
    parts = carried if base == "stationary" else [base.replace("_", " "), *carried]
    return " + ".join(parts or ["stationary"]).capitalize()


def describe(detector, result, values, query, seconds):
    """The result as JSON: the summary of `Result.to_dict` and what the page draws."""
    out = result.to_dict()
    out["name"] = series_name(result.base, result.event_types, result.seasonal_periods)
    score = result.gate_score
    gate = None if query.gate == "off" else float(detector.config["gate_thresholds"][query.gate])
    out["gate_score"] = None if score != score else round(score, 4)
    out["gate_threshold"] = gate
    out["gate_fired"] = gate is not None and score >= gate
    out["length"] = len(values)
    out["probabilities"] = {name: rounded(result.event_probabilities[j], 3) for j, name in enumerate(EVENT_TYPES)}
    if query.events == "unet":
        out["thresholds"] = {name: round(value, 3) for name, value in zip(EVENT_TYPES, detector.thresholds)}
    else:
        out["thresholds"] = {name: value for name, value in cnn_thresholds().items() if name != CONTEXTUAL}
    if result.contextual_probabilities is not None:
        out["probabilities"][CONTEXTUAL] = rounded(result.contextual_probabilities, 3)
        out["thresholds"][CONTEXTUAL] = None
    out["adjusted"] = [float(f"{v:.6g}") for v in result.series] if result.seasonal_periods else None
    out["seconds"] = round(seconds, 2)
    return out


def answer(query, keep=True, ticket=None):
    """The answer to one query as JSON, and whether it was kept from an earlier run of the same example."""
    low, high = MIN_POINTS, setting("MAX_POINTS", 10000)
    values = np.asarray(query.values, dtype=np.float64)
    if not low <= len(values) <= high:
        raise HTTPException(422, f"The series has {len(values):,} values; this page accepts {low} to {high:,}.")
    if not np.isfinite(values).all():
        raise HTTPException(422, "The series holds missing or infinite values; fill or remove them first.")
    if float(values.max()) == float(values.min()):
        raise HTTPException(422, "Every value of the series is the same.")
    key = ANSWERS.key(values, query)
    if key in ANSWERS.kept:
        return ANSWERS.kept[key], True
    try:
        detector, result, seconds = MODELS.predict(
            values, ticket=ticket, deseasonalize=query.deseasonalize,
            gate_threshold=None if query.gate == "off" else query.gate, events=query.events, contextual=query.contextual)
    except Stopped:
        raise HTTPException(409, "The analysis was stopped.") from None
    except (ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from None
    body = json.dumps(describe(detector, result, values, query, seconds), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")
    if keep and key is not None:
        ANSWERS.kept[key] = body
    return body, False


def warm(numbers=None):
    """Computes the answers of the example series with the choices the page starts with, the shortest series
    first, so that a visitor who chooses an example does not wait.  The first run after the start is several times
    slower than the ones that follow, and the time goes into the answer: that run is made once more and not kept."""
    series, _ = examples()
    order = sorted(range(len(series)) if numbers is None else numbers, key=lambda j: len(series[j]))
    for j, keep in [(j, False) for j in order[:1]] + [(j, True) for j in order]:
        try:
            answer(Query(values=served(series[j])), keep=keep)
        except Exception:                # it is computed when a visitor asks for it
            pass


def begin():
    MODELS.get()
    if os.environ.get("TSDETECT_DEMO_WARM", "1") != "0":
        warm()


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=begin, daemon=True).start()           # the page answers while the networks load
    yield


app = FastAPI(title="ts-detection demo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def fixed_address():
    """TSDETECT_DEMO_URL as (scheme, host), or None when it is not set or is not an address."""
    found = re.fullmatch(r"(https?)://([A-Za-z0-9.-]{1,253}(?::\d{1,5})?)/?", os.environ.get("TSDETECT_DEMO_URL", "").strip())
    return (found.group(1), found.group(2).lower()) if found else None


def public_address(request):
    """Where visitors reach the page: TSDETECT_DEMO_URL, otherwise the name the request was sent to."""
    fixed = fixed_address()
    if fixed:
        return f"{fixed[0]}://{fixed[1]}"
    host = request.headers.get("host", "")
    if not re.fullmatch(r"[A-Za-z0-9.-]{1,253}(?::\d{1,5})?", host):
        return None
    scheme = request.url.scheme
    if os.environ.get("TSDETECT_DEMO_TRUST_PROXY") == "1" and request.headers.get("x-forwarded-proto") in ("http", "https"):
        scheme = request.headers["x-forwarded-proto"]
    return f"{scheme}://{host.lower()}"


def visits_token():
    """The token of the visit counter, when one is set and has the form of one."""
    token = os.environ.get("TSDETECT_DEMO_ANALYTICS", "").strip()
    return token if re.fullmatch(r"[0-9a-f]{32}", token) else ""


def about(address, language="en"):
    """The structured data of the page at this address, as the tag that goes into its head."""
    own = PAGES[language]
    data = {**ABOUT, "url": address + own["path"], "image": address + "/static/og.png", "softwareVersion": tsdetect.__version__,
            "inLanguage": language, **{name: own[name] for name in ("description", "featureList") if name in own}}
    return '<script type="application/ld+json">' + json.dumps(data, ensure_ascii=False).replace("<", "\\u003c") + "</script>"


def indexnow_key():
    """The key that shows search engines which take IndexNow that a notice about this site comes from the site."""
    key = os.environ.get("TSDETECT_DEMO_INDEXNOW", "").strip()
    return key if re.fullmatch(r"[0-9a-f]{32}", key) else ""


def over_https(request):
    """Whether the visitor reached the page over HTTPS: said by the proxy in front of it when there is one."""
    if os.environ.get("TSDETECT_DEMO_TRUST_PROXY") == "1" and request.headers.get("x-forwarded-proto") in ("http", "https"):
        return request.headers["x-forwarded-proto"] == "https"
    return request.url.scheme == "https"


def with_www(request):
    """The same address with "www.", when the page was asked for under the name of TSDETECT_DEMO_URL without it."""
    fixed = fixed_address()
    if not fixed or not fixed[1].startswith("www.") or request.headers.get("host", "").lower() != fixed[1][4:]:
        return None
    return f"{fixed[0]}://{fixed[1]}{request.url.path}" + (f"?{request.url.query}" if request.url.query else "")


@app.middleware("http")
async def guard(request, call_next):
    moved = with_www(request)
    if moved:
        response = RedirectResponse(moved, status_code=301 if request.method in ("GET", "HEAD") else 308)
    elif int(request.headers.get("content-length") or 0) > (MAX_UPLOAD if request.url.path.endswith("/api/read") else MAX_BODY):
        response = JSONResponse({"detail": "The request is too large."}, status_code=413)
    else:
        response = await call_next(request)
    for name, value in HEADERS.items():          # the page may have set a policy of its own: see VISITS
        response.headers.setdefault(name, value)
    if over_https(request):
        response.headers["Strict-Transport-Security"] = HTTPS_ONLY
    if "/static/" in request.url.path:           # the page and its files are checked again on every visit, so they stay in step
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.exception_handler(StarletteHTTPException)
async def problem(request, error):
    """An address that does not exist gets a page when a browser asks for it; everything else gets JSON."""
    path = request.url.path
    if (error.status_code == 404 and request.method in ("GET", "HEAD") and not path.startswith(("/api/", "/static/"))
            and "text/html" in request.headers.get("accept", "")):
        text = (HERE / "static" / "404.html").read_text(encoding="utf-8")
        return HTMLResponse(text.replace("{root}", "../" * (path.count("/") - 1)), status_code=404)
    return JSONResponse({"detail": error.detail}, status_code=error.status_code, headers=getattr(error, "headers", None))


def written(request, language):
    """The page in one language, with what the server knows written into it."""
    own, address = PAGES[language], public_address(request)
    tags = ""
    if address:
        tags = PREVIEW.format(address=html.escape(address, quote=True), path=own["path"], locale=own["locale"], other=own["other"],
                              picture=html.escape(own["picture"], quote=True)) + "\n" + about(address, language)
    token = visits_token()
    text = (HERE / "static" / own["file"]).read_text(encoding="utf-8").replace("<!--preview-->", tags)
    text = text.replace("<!--visits-->", VISITS.format(token=token) if token else "")
    text = text.replace("<!--ratings-note-->", own["ratings"] if RATINGS is not None else "")
    body = text.replace("<!--visits-note-->", own["visits"] if token else "").encode("utf-8")
    headers = {"Cache-Control": "no-cache", "ETag": '"' + hashlib.sha256(body).hexdigest()[:32] + '"'}
    if token:
        headers["Content-Security-Policy"] = HEADERS["Content-Security-Policy"] + VISITS_POLICY
    if request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="text/html; charset=utf-8", headers=headers)


@app.api_route("/", methods=["GET", "HEAD"])
def page(request: Request):
    return written(request, "en")


@app.api_route("/tr", methods=["GET", "HEAD"])
def page_in_turkish(request: Request):
    return written(request, "tr")


@app.api_route("/tr/", methods=["GET", "HEAD"])
def page_in_turkish_with_a_slash(request: Request):
    """The Turkish page has one address: the files it loads are named from there."""
    return RedirectResponse("/tr" + ("?" + request.url.query if request.url.query else ""), status_code=301)


@app.get("/robots.txt")
def robots(request: Request):
    address = public_address(request)
    return PlainTextResponse("User-agent: *\nAllow: /\nDisallow: /api/\n" + (f"\nSitemap: {address}/sitemap.xml\n" if address else ""))


@app.get("/sitemap.xml")
def sitemap(request: Request):
    """The addresses of the site, for search engines."""
    address = public_address(request)
    if not address:
        raise HTTPException(404, "Not Found")
    root = html.escape(address)
    same = "".join(f'<xhtml:link rel="alternate" hreflang="{language}" href="{root}{path}"/>'
                   for language, path in (("en", "/"), ("tr", "/tr"), ("x-default", "/")))
    pages = "".join(f"<url><loc>{root}{own['path']}</loc>{same}</url>" for own in PAGES.values())
    return Response('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
                    'xmlns:xhtml="http://www.w3.org/1999/xhtml">' + pages + "</urlset>\n", media_type="application/xml")


@app.get("/{name}.txt")
def key_file(name: str):
    """The key file of IndexNow, at the address the protocol asks for; every other name is not there."""
    if not indexnow_key() or name != indexnow_key():
        raise HTTPException(404, "Not Found")
    return PlainTextResponse(indexnow_key())


@app.get("/healthz")
def health():
    return {"ready": MODELS.detector is not None}


@app.get("/api/info")
def info():
    series, labels = examples()
    return {
        "version": tsdetect.__version__,
        "min_points": MIN_POINTS,
        "max_points": setting("MAX_POINTS", 10000),
        "base_types": list(BASE_TYPES),
        "event_types": list(EVENT_TYPES) + [CONTEXTUAL],
        "max_upload": MAX_UPLOAD,
        "ratings": RATINGS is not None,
        "formats": ["csv", "txt", "tsv"] + [name.lstrip(".") for name in READABLE],
        "examples": [{"id": j, "length": len(series[j]), "truth": item["truth"], "preview": preview(series[j]),
                      "name": series_name(item["truth"]["base"], item["truth"]["events"], item["truth"]["seasonal_periods"])}
                     for j, item in enumerate(labels)],
    }


@app.get("/api/examples/{number}")
def example(number: int):
    series, labels = examples()
    if not 0 <= number < len(labels):
        raise HTTPException(404, "There is no such example.")
    return {"id": number, "truth": labels[number]["truth"], "values": served(series[number])}


@app.post("/api/read")
async def read(request: Request, name: str = ""):
    """An uploaded Excel, Parquet or NumPy file -> its numeric columns. The file is not kept."""
    LIMITER.check(client_of(request))
    kind = READABLE.get(Path(name).suffix.lower())
    if kind is None:
        raise HTTPException(422, "This kind of file is not read here. Use CSV, TXT, XLSX, XLS, Parquet or NPZ.")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "The file is larger than 5 MB.")
    if not data:
        raise HTTPException(422, "The file is empty.")
    return await run_in_threadpool(read_table, bytes(data), kind)


@app.post("/api/predict")
def predict(query: Query, request: Request):
    LIMITER.check(client_of(request))
    ticket = request.headers.get("x-ticket", "")
    body, kept = answer(query, ticket=ticket if TICKET.fullmatch(ticket) else None)
    return Response(body, media_type="application/json", headers={"X-Answer": "kept"} if kept else None)


@app.post("/api/rate")
def rate(rating: Rating, request: Request):
    """A visitor's marks for one result and for the page. Nothing about the visitor is stored with them."""
    LIMITER.check(client_of(request))
    if RATINGS is None:
        raise HTTPException(503, "Ratings are not kept here.")
    if rating.result is None and rating.site is None:
        raise HTTPException(422, "A rating needs at least one mark.")
    answered = rating.answer.model_dump() if rating.answer else None
    if answered and not set(answered["found"]) <= set(EVENT_TYPES) | {CONTEXTUAL}:
        raise HTTPException(422, "The rating names an event type that does not exist.")
    values = rating.values
    if values is not None and not (MIN_POINTS <= len(values) <= setting("MAX_POINTS", 10000) and np.isfinite(values).all()):
        raise HTTPException(422, "The series cannot be stored as it is.")
    try:
        RATINGS.save({"id": rating.id, "result_stars": rating.result, "site_stars": rating.site, "wrong": rating.wrong or None,
                      "note": rating.note.strip(), "summary": answered, "lang": rating.lang, "version": tsdetect.__version__,
                      "series": values})
    except ratings.Full:
        raise HTTPException(429, "There are enough ratings for today. Thank you.") from None
    except Exception:
        raise HTTPException(503, "The rating could not be saved. Try again in a moment.") from None
    return Response(status_code=204)


def ratings_key():
    key = os.environ.get("TSDETECT_DEMO_RATINGS_KEY", "").strip()
    return key if len(key) >= 32 else ""


@app.get("/api/ratings")
def read_ratings(request: Request, rows: int = 0, series: bool = False):
    """The ratings, for who holds the key: how many there are and, with `rows`, the latest of them (with `series`, the
    series that were sent too). Without the key the address answers as one that does not exist."""
    LIMITER.check(client_of(request))
    key, given = ratings_key(), request.headers.get("authorization", "")
    if RATINGS is None or not key or not hmac.compare_digest(given.encode("utf-8"), ("Bearer " + key).encode("utf-8")):
        raise HTTPException(404, "Not Found")
    try:
        body = {"summary": RATINGS.summary(), "rows": RATINGS.rows(min(rows, 100000), series=series) if rows > 0 else []}
    except Exception:
        raise HTTPException(503, "The ratings could not be read.") from None
    return JSONResponse(body, headers={"Cache-Control": "no-store"})


@app.delete("/api/ratings/{name}")
def remove_rating(name: str, request: Request):
    """Takes one rating out of the store, for who holds the key: a rating that was a test, or that is not one at all."""
    LIMITER.check(client_of(request))
    key, given = ratings_key(), request.headers.get("authorization", "")
    if RATINGS is None or not key or not hmac.compare_digest(given.encode("utf-8"), ("Bearer " + key).encode("utf-8")):
        raise HTTPException(404, "Not Found")
    try:
        RATINGS.remove(name)
    except Exception:
        raise HTTPException(503, "The rating could not be removed.") from None
    return Response(status_code=204)


@app.get("/api/progress/{ticket}")
def progress(ticket: str, request: Request):
    """Where the series that was sent with this ticket stands: waiting (and how many are ahead), or its step."""
    WATCHERS.check(client_of(request), 300)
    return JSONResponse(MODELS.where(ticket) if TICKET.fullmatch(ticket) else {"stage": "unknown"},
                        headers={"Cache-Control": "no-store"})


@app.post("/api/stop/{ticket}")
def stop(ticket: str, request: Request):
    """The visitor gave the series up: it leaves the line, or its work ends at the next step."""
    WATCHERS.check(client_of(request), 300)
    if TICKET.fullmatch(ticket):
        MODELS.stop(ticket)
    return Response(status_code=204)


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description="Web page for the ts-detection detector")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    uvicorn.run(app, host=arguments.host, port=arguments.port, workers=1)


if __name__ == "__main__":
    main()
