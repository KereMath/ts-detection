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
| `TSDETECT_DEMO_TRUST_PROXY` | off | `1` behind a reverse proxy: the client address comes from `X-Forwarded-For`, and `X-Forwarded-Proto` says whether the visit came over HTTPS |
| `TSDETECT_DEMO_URL` | not set | public address of the page, such as `https://www.example.org`: it goes into the link preview, and a visit to the same name without `www.` is sent there. Without it the preview uses the name the request was sent to |
| `TSDETECT_DEMO_WARM` | on | `0`: the answers of the example series are not computed when the page starts |
| `TSDETECT_DEMO_ANALYTICS` | not set | token of the site at Cloudflare Web Analytics: the page then counts its visits there, and says so |
| `TSDETECT_DEMO_INDEXNOW` | not set | key of the site for IndexNow (32 hexadecimal digits): it is served at `/<key>.txt`, as that protocol asks |
| `TSDETECT_DEMO_RATINGS` | not set | a file: the ratings that visitors give are kept there (SQLite) |
| `DATABASE_URL` | not set | a PostgreSQL address: the ratings are kept in that database (needs `psycopg`) |
| `TSDETECT_DEMO_RATINGS_KEY` | not set | a secret of 32 characters or more: who sends it reads the ratings at `/api/ratings` |

**Files.** CSV, TXT and TSV files are read in the browser. XLSX, XLS, Parquet and NPZ / NPY files (up to 5 MB) are sent to the server, where `read_file.py` reads them in a process of its own, with limits on memory and CPU time on Linux, and sends back the columns of numbers; a file with several such columns gets a column list on the page. From a workbook the first sheet is read. The `Dockerfile` in this folder installs the three reading libraries (and `defusedxml`).

One series is analysed at a time, in one process. A series of 500 points takes about a second on a CPU, one of 10,000 points about ten seconds (most of it in the seasonality step). A long series with a strong cycle is much heavier: the seasonality step fits seasonal models to it, on one core, and a series of 6,000 points with a cycle of 52 steps takes 22 seconds on a desktop and 40 seconds on a small shared server, one of 10,000 points 34 and 53 seconds. The memory of the process stays near 1.5 GB. The series are processed in memory; they are not stored and not logged. The page loads nothing from other sites and uses relative addresses, so it also works under a path prefix of a reverse proxy.

**Examples.** Each example card carries the label its series was generated with, and the result says whether the answer of the detector agrees with it. The answers of the ten examples are computed when the page starts (about a minute of CPU, in the background) and kept, so an example answers at once; another set of choices is computed once and kept as well. A series that a visitor brings is never kept.

**Result.** The score of an event type has a panel of its own; a panel whose score stays under half of its threshold is folded to one row and can be opened. The chart can be saved as a PNG, the events and the scores per time step as CSV, the whole answer as JSON. The page also shows the Python code for the chosen settings.

**Looking closer.** A stretch of the chart is zoomed into by dragging across it, by a pinch of two fingers, with Ctrl and the wheel, or with the `+` and `-` keys; a double click, two quick taps or the `0` key bring the whole series back. The strip above the chart shows the whole series with a frame around the part that is shown; the frame can be moved and its ends dragged. A row of the events table brings the chart to its event. The chart can be laid over the whole screen, and on a phone that is held upright the page says that the chart is wider with the phone turned.

**Input.** Numbers written as `1.234,5` or `1,234.5` are read as such when every entry fits, and the page says how it read them. Entries that are not numbers can be skipped, and of a series longer than the limit the first or the last part can be analysed.

**Waiting.** Series are analysed in the order they came. The page sends a ticket with a series (header `X-Ticket`); with it `/api/progress/<ticket>` says how many series are ahead or which step the detector is at, and `/api/stop/<ticket>` takes the series out of the line or ends its work at the next step. The page shows this while it waits, with a Stop button.

**Links.** The address of the page follows what it shows: the example, the choices, and on the chart of an example the part that is shown and the place of the readout, as in `?example=2&events=cnn_bilstm&gate=balanced&contextual=1&seasonality=0&from=300&to=450&at=385`. The chart of an example has a button that copies this link (on a phone it opens the share sheet). A series that a visitor brought is not kept, so its link carries the choices only.

**Headers.** Every answer carries a content security policy that allows nothing from other sites and nothing inline. An answer that went out over HTTPS also carries `Strict-Transport-Security` for one year, for the name of the page only.

**Turkish.** `/tr` is the same page in Turkish, and each page links to the other with the query kept, so a link to an example opens the same example in the other language. `static/index.tr.html` is `index.html` with its texts translated; `static/tr.js`, loaded only there, holds the Turkish of every text that `app.js` writes (asked for by key, with the English as the fallback) and of what the server says when it turns a series down. Numbers follow the language (`0,95` and `10.000`); what is downloaded (CSV, JSON) is the same on both pages. The tests keep the two in step: the two pages must have the same tags, every key that `app.js` asks for must be in `tr.js`, and every message of the server must have its Turkish. Both pages name each other in `hreflang` links and in `/sitemap.xml`.

**Search engines.** The head of the page carries a block of structured data (schema.org `WebApplication`) with the address, the version and the links of the project. `/sitemap.xml` lists the addresses of the site and `/robots.txt` points to it. With `TSDETECT_DEMO_INDEXNOW` set, a change of the page can be announced to the search engines that take IndexNow: `https://api.indexnow.org/indexnow?url=<address>&key=<key>`.

**Visits.** With `TSDETECT_DEMO_ANALYTICS` set, the page loads the script of Cloudflare Web Analytics, which counts visits without cookies; the policy of the page, and of the page only, then lets in that script and the address it reports to. The script is told not to follow changes of the address, because the page rewrites its own address while the chart is moved. Without the setting nothing is loaded from another site.

**Ratings.** With a place to keep them (`TSDETECT_DEMO_RATINGS` or `DATABASE_URL`), the page shows a card under a result: five stars for the result, on a series that the visitor brought, and five for the page. A star is saved when it is chosen. With a mark for the result the visitor can add a note and, with a box that starts empty, send the series; at three stars or fewer the page also asks what was wrong. A rating is stored with a summary of the answer it is about (length, options, base type, how many events of each type, cycles) and with nothing about the visitor: no address, no name of a browser. The series is stored only with that box ticked. A day takes at most 2,000 ratings and 200 series. `python demo/ratings.py` counts them, `--rows 20` prints the latest, `--export out.jsonl` writes all of them, `--remove <id>` takes one out; with `--site <address>` and the secret of that page in `TSDETECT_DEMO_RATINGS_KEY` the same script reads a page that runs elsewhere. With no place set, the page asks for none.
