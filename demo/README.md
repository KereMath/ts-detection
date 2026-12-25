# Demo page

A web page for the detector: choose an example, paste a series or upload a file, and see its base type, the stationarity decision, the events and a chart of where they are. The CNN–BiLSTM event models and the contextual-anomaly model can be switched on from the page, and the page says what each step of the system did.

A hosted copy runs at https://www.ts-detect.com.

```bash
pip install fastapi uvicorn      # next to tsdetect
pip install openpyxl xlrd pyarrow        # only for Excel and Parquet uploads
python demo/app.py               # http://127.0.0.1:8765
python demo/app.py --host 0.0.0.0 --port 8080
```

In a clone of the repository the page uses `weights/` and offers the ten example series; with only the package installed it downloads the weights from the Hugging Face Hub on the first start.

| Environment variable | Default | Meaning |
|---|---|---|
| `TSDETECT_DEMO_MAX_POINTS` | 10000 | longest series that is accepted (the shortest is 50) |
| `TSDETECT_DEMO_THREADS` | 4 | CPU threads of torch |
| `TSDETECT_DEMO_DEVICE` | `cpu` | `cuda` to use a GPU |
| `TSDETECT_DEMO_RATE` | 30 | requests per minute for one client |
| `TSDETECT_DEMO_WAITING` | 4 | requests that may wait for the networks at the same time |
| `TSDETECT_DEMO_TRUST_PROXY` | off | `1` behind a reverse proxy: the client address comes from `X-Forwarded-For` |

**Files.** CSV, TXT and TSV files are read in the browser. XLSX, XLS, Parquet and NPZ / NPY files (up to 5 MB) are sent to the server, where `read_file.py` reads them in a process of its own, with limits on memory and CPU time on Linux, and sends back the columns of numbers; a file with several such columns gets a column list on the page. From a workbook the first sheet is read. The `Dockerfile` in this folder installs the three reading libraries (and `defusedxml`).

One series is analysed at a time, in one process. A series of 500 points takes about a second on a CPU, one of 10,000 points about ten seconds (most of it in the seasonality step). The series are processed in memory; they are not stored and not logged. The page loads nothing from other sites and uses relative addresses, so it also works under a path prefix of a reverse proxy.

A link can carry the choices: `?example=2&events=cnn_bilstm&gate=balanced&contextual=1&seasonality=0&at=385`.
