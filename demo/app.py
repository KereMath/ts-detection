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

One series is analysed at a time. The series are processed in memory; they are not stored and not logged.
The answers of the ten example series are kept, so an example is computed once; a visitor's own series never is.
Text files are read in the browser. Excel, Parquet and NumPy files are read by read_file.py in a process of its own.
"""
import argparse
import hashlib
import html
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
from pydantic import BaseModel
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
# What a link to the page shows where it is shared. These tags need the full address of the page, so they are written here.
PREVIEW = """<link rel="canonical" href="{address}/">
<meta property="og:url" content="{address}/">
<meta property="og:image" content="{address}/static/og.png">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A time series with a mean shift marked on it, under the line: What is in this time series?">
<meta name="twitter:image" content="{address}/static/og.png">"""


def setting(name, default):
    return int(os.environ.get("TSDETECT_DEMO_" + name, default))


class Models:
    """The detector, loaded once, and the lock that lets one series through at a time."""

    def __init__(self):
        self.detector = None
        self.loading = threading.Lock()
        self.running = threading.Lock()
        self.waiting = 0
        self.counter = threading.Lock()

    def get(self):
        with self.loading:
            if self.detector is None:
                import torch
                torch.set_num_threads(setting("THREADS", 4))
                self.detector = tsdetect.Detector(device=os.environ.get("TSDETECT_DEMO_DEVICE", "cpu"))
            return self.detector

    def predict(self, values, **options):
        with self.counter:
            if self.waiting >= setting("WAITING", 4) + 1:
                raise HTTPException(503, "The demo is busy. Try again in a moment.")
            self.waiting += 1
        try:
            detector = self.get()
            with self.running:
                started = time.perf_counter()
                result = detector.predict(values, **options)
                return detector, result, time.perf_counter() - started
        finally:
            with self.counter:
                self.waiting -= 1


class Limiter:
    """At most `rate` requests per minute for one client address."""

    def __init__(self):
        self.seen = {}
        self.lock = threading.Lock()

    def check(self, client):
        rate, now = setting("RATE", 30), time.monotonic()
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
ANSWERS = Answers()


class Query(BaseModel):
    values: list[float]
    deseasonalize: bool = True
    gate: Literal["default", "balanced", "off"] = "default"
    events: Literal["unet", "cnn_bilstm"] = "unet"
    contextual: bool = False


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


def answer(query, keep=True):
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
            values, deseasonalize=query.deseasonalize, gate_threshold=None if query.gate == "off" else query.gate,
            events=query.events, contextual=query.contextual)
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
    response.headers.update(HEADERS)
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


@app.api_route("/", methods=["GET", "HEAD"])
def page(request: Request):
    address = public_address(request)
    tags = PREVIEW.format(address=html.escape(address, quote=True)) if address else ""
    body = (HERE / "static" / "index.html").read_text(encoding="utf-8").replace("<!--preview-->", tags).encode("utf-8")
    headers = {"Cache-Control": "no-cache", "ETag": '"' + hashlib.sha256(body).hexdigest()[:32] + '"'}
    if request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="text/html; charset=utf-8", headers=headers)


@app.get("/robots.txt")
def robots():
    return PlainTextResponse("User-agent: *\nAllow: /\nDisallow: /api/\n")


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
    body, kept = answer(query)
    return Response(body, media_type="application/json", headers={"X-Answer": "kept"} if kept else None)


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description="Web page for the ts-detection detector")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    uvicorn.run(app, host=arguments.host, port=arguments.port, workers=1)


if __name__ == "__main__":
    main()
