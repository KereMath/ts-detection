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

One series is analysed at a time. The series are processed in memory; they are not stored and not logged.
Text files are read in the browser. Excel, Parquet and NumPy files are read by read_file.py in a process of its own.
"""
import argparse
import json
import os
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
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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


MODELS = Models()
LIMITER = Limiter()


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


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=MODELS.get, daemon=True).start()      # the page answers while the networks load
    yield


app = FastAPI(title="ts-detection demo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.middleware("http")
async def guard(request, call_next):
    if int(request.headers.get("content-length") or 0) > (MAX_UPLOAD if request.url.path.endswith("/api/read") else MAX_BODY):
        response = JSONResponse({"detail": "The request is too large."}, status_code=413)
    else:
        response = await call_next(request)
    response.headers.update(HEADERS)
    if "/static/" in request.url.path:           # the page and its files are checked again on every visit, so they stay in step
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def page():
    return FileResponse(HERE / "static" / "index.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})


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
    return {"id": number, "truth": labels[number]["truth"], "values": [float(f"{v:.10g}") for v in series[number]]}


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
    low, high = MIN_POINTS, setting("MAX_POINTS", 10000)
    values = np.asarray(query.values, dtype=np.float64)
    if not low <= len(values) <= high:
        raise HTTPException(422, f"The series has {len(values):,} values; this page accepts {low} to {high:,}.")
    if not np.isfinite(values).all():
        raise HTTPException(422, "The series holds missing or infinite values; fill or remove them first.")
    if float(values.max()) == float(values.min()):
        raise HTTPException(422, "Every value of the series is the same.")
    try:
        detector, result, seconds = MODELS.predict(
            values, deseasonalize=query.deseasonalize, gate_threshold=None if query.gate == "off" else query.gate,
            events=query.events, contextual=query.contextual)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from None
    return describe(detector, result, values, query, seconds)


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description="Web page for the ts-detection detector")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    uvicorn.run(app, host=arguments.host, port=arguments.port, workers=1)


if __name__ == "__main__":
    main()
