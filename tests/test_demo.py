"""The demo page: its answers against the detector, the files it reads, and its limits."""
import importlib.util
import io
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from tsdetect.labels import CONTEXTUAL, EVENT_TYPES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
os.environ["TSDETECT_DEMO_WARM"] = "0"          # the page does not compute the examples when it starts: a test asks for what it needs
os.environ.pop("TSDETECT_DEMO_URL", None)
os.environ.pop("TSDETECT_DEMO_ANALYTICS", None)
os.environ.pop("TSDETECT_DEMO_INDEXNOW", None)
os.environ.pop("TSDETECT_DEMO_RATINGS", None)        # no ratings are kept unless a test gives a place for them
os.environ.pop("DATABASE_URL", None)
os.environ.pop("TSDETECT_DEMO_RATINGS_KEY", None)


def load(name):
    spec = importlib.util.spec_from_file_location("tsdetect_" + name, ROOT / "demo" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = load("app")
DATA = np.load(ROOT / "examples" / "examples.npz")


@pytest.fixture(scope="module")
def client():
    with TestClient(demo.app) as started:
        yield started


@pytest.fixture(autouse=True)
def fresh_limits():
    demo.LIMITER.seen.clear()
    demo.WATCHERS.seen.clear()


def spans(events):
    return [(e["type"], e["start"], e["end"]) if isinstance(e, dict) else (e.type, e.start, e.end) for e in events]


def test_page(client):
    page = client.get("/")
    assert page.status_code == 200 and "ts-detection" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert "style=" not in page.text and "<script>" not in page.text          # nothing inline: the policy would block it
    assert all(client.get("/static/" + name).status_code == 200 for name in ("app.js", "style.css", "favicon.svg", "og.png", "icon-180.png"))
    info = client.get("/api/info").json()
    assert info["min_points"] == 50 and [item["length"] for item in info["examples"]] == [len(DATA[f"series_{j}"]) for j in range(10)]
    assert info["formats"] == ["csv", "txt", "tsv", "xlsx", "xls", "parquet", "npz", "npy"]
    assert all(len(item["preview"]) <= 96 and 0 <= min(item["preview"]) and max(item["preview"]) <= 1 for item in info["examples"])
    example = client.get("/api/examples/3").json()
    assert np.allclose(example["values"], DATA["series_3"], rtol=1e-9) and client.get("/api/examples/10").status_code == 404


def test_addresses(client, monkeypatch):
    """The link preview, the page for an address that does not exist, and the name without "www."."""
    page = client.get("/")
    assert '<meta property="og:image" content="http://testserver/static/og.png">' in page.text and "<!--preview-->" not in page.text
    assert client.get("/static/og.png").headers["content-type"] == "image/png"
    assert client.get("/", headers={"If-None-Match": page.headers["etag"]}).status_code == 304
    assert client.head("/").status_code == 200 and "Disallow: /api/" in client.get("/robots.txt").text
    lost = client.get("/no/such/page", headers={"Accept": "text/html,*/*"})
    assert lost.status_code == 404 and 'href="../../static/style.css"' in lost.text and 'href=".././"' not in lost.text
    assert "There is no page" in lost.text and "default-src 'self'" in lost.headers["content-security-policy"]
    assert "style=" not in lost.text and "<script" not in lost.text
    assert client.get("/no-such-page").json() == {"detail": "Not Found"}                 # a program gets JSON, as before
    assert client.get("/api/nothing", headers={"Accept": "text/html"}).json() == {"detail": "Not Found"}
    assert client.get("/static/nothing.js", headers={"Accept": "text/html"}).json() == {"detail": "Not Found"}
    assert 'og:image' not in client.get("/", headers={"Host": 'x"><b>'}).text                # a name that is not a name is not written
    monkeypatch.setenv("TSDETECT_DEMO_URL", "https://www.example.org/")
    assert '<link rel="canonical" href="https://www.example.org/">' in client.get("/").text
    moved = client.get("/?example=2", headers={"Host": "example.org"}, follow_redirects=False)
    assert (moved.status_code, moved.headers["location"]) == (301, "https://www.example.org/?example=2")
    posted = client.post("/api/predict", json={"values": [1.0]}, headers={"Host": "EXAMPLE.org"}, follow_redirects=False)
    assert (posted.status_code, posted.headers["location"]) == (308, "https://www.example.org/api/predict")
    assert client.get("/", headers={"Host": "www.example.org"}).status_code == 200
    assert client.get("/", headers={"Host": "other.example.org"}, follow_redirects=False).status_code == 200
    monkeypatch.setenv("TSDETECT_DEMO_URL", "javascript:alert(1)")
    assert "javascript" not in client.get("/").text and "http://testserver/static/og.png" in client.get("/").text


def test_https_only(client, monkeypatch):
    """A visit over HTTPS is told to keep to HTTPS; a visit over HTTP is not, and neither are the other names of the domain."""
    assert "strict-transport-security" not in client.get("/").headers
    assert "strict-transport-security" not in client.get("/", headers={"X-Forwarded-Proto": "https"}).headers    # no proxy to believe
    monkeypatch.setenv("TSDETECT_DEMO_TRUST_PROXY", "1")
    for path in ("/", "/static/app.js", "/api/info", "/healthz", "/no-such-page"):
        assert client.get(path, headers={"X-Forwarded-Proto": "https"}).headers["strict-transport-security"] == "max-age=31536000"
    assert "strict-transport-security" not in client.get("/", headers={"X-Forwarded-Proto": "http"}).headers
    monkeypatch.setenv("TSDETECT_DEMO_URL", "https://www.example.org/")
    moved = client.get("/", headers={"Host": "example.org", "X-Forwarded-Proto": "https"}, follow_redirects=False)
    assert moved.status_code == 301 and moved.headers["strict-transport-security"] == "max-age=31536000"


def test_search_engines(client, monkeypatch):
    """What a search engine is given: the words in the head, the structured data, the list of addresses, the IndexNow key."""
    import json
    import re
    page = client.get("/").text
    assert "anomaly" in re.search(r"<title>(.*?)</title>", page).group(1) and "change point" in page
    assert len(re.search(r'<meta name="description" content="([^"]*)">', page).group(1)) <= 160
    data = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', page).group(1))
    assert (data["@type"], data["name"], data["url"]) == ("WebApplication", "ts-detection", "http://testserver/")
    assert data["softwareVersion"] == demo.tsdetect.__version__ and data["offers"]["price"] == "0" and "author" not in data
    assert client.get("/robots.txt").text.endswith("Sitemap: http://testserver/sitemap.xml\n")
    listed = client.get("/sitemap.xml")
    assert listed.headers["content-type"].startswith("application/xml") and "<loc>http://testserver/</loc>" in listed.text
    monkeypatch.setenv("TSDETECT_DEMO_URL", "https://www.example.org/")
    assert "<loc>https://www.example.org/</loc>" in client.get("/sitemap.xml").text
    assert "Sitemap: https://www.example.org/sitemap.xml" in client.get("/robots.txt").text
    assert '"url": "https://www.example.org/"' in client.get("/").text
    key = "0123456789abcdef0123456789abcdef"
    assert client.get(f"/{key}.txt").status_code == 404                                   # no key is set
    monkeypatch.setenv("TSDETECT_DEMO_INDEXNOW", key)
    assert client.get(f"/{key}.txt").text == key and client.get("/" + key[::-1] + ".txt").status_code == 404
    assert client.get("/robots.txt").status_code == 200 and client.get("/anything.txt").status_code == 404
    monkeypatch.setenv("TSDETECT_DEMO_INDEXNOW", "../app")
    assert client.get("/../app.txt").status_code == 404 and client.get("/app.txt").status_code == 404


def test_visits(client, monkeypatch):
    """Without a token nothing comes from another site; with one, the counter is in the page and only the page lets it in."""
    page = client.get("/")
    assert "cloudflareinsights" not in page.text and "<!--visits" not in page.text
    assert "cloudflareinsights" not in page.headers["content-security-policy"]
    monkeypatch.setenv("TSDETECT_DEMO_ANALYTICS", "0123456789abcdef0123456789abcdef")
    page = client.get("/")
    assert """data-cf-beacon='{"token": "0123456789abcdef0123456789abcdef", "spa": false}'></script>""" in page.text
    assert "Cloudflare Web Analytics, which sets no cookies.</p>" in page.text and "<!--visits" not in page.text
    assert "style=" not in page.text and "<script>" not in page.text
    policy = page.headers["content-security-policy"]
    assert policy.startswith("default-src 'self'; ") and "frame-ancestors 'none'" in policy
    assert "script-src 'self' https://static.cloudflareinsights.com" in policy
    assert "connect-src 'self' https://cloudflareinsights.com" in policy
    again = client.get("/", headers={"If-None-Match": page.headers["etag"]})
    assert again.status_code == 304 and again.headers["content-security-policy"] == policy
    for path in ("/static/app.js", "/api/info", "/healthz", "/no-such-page"):                # the page only
        assert "cloudflareinsights" not in client.get(path).headers["content-security-policy"]
    lost = client.get("/no/such/page", headers={"Accept": "text/html,*/*"})
    assert "cloudflareinsights" not in lost.text and "cloudflareinsights" not in lost.headers["content-security-policy"]
    for wrong in ('"><script>alert(1)</script>', "0123456789ABCDEF0123456789ABCDEF", "0123"):       # not a token: not written
        monkeypatch.setenv("TSDETECT_DEMO_ANALYTICS", wrong)
        page = client.get("/")
        assert "alert" not in page.text and "cloudflareinsights" not in page.text + page.headers["content-security-policy"]


def rating(**changes):
    body = {"id": "0123456789abcdef-0001", "result": 2, "site": 5, "wrong": ["base", "place"], "note": " the shift is later ", "lang": "en",
            "answer": {"length": 120, "example": None, "deseasonalize": True, "gate": "default", "events": "unet", "contextual": False,
                       "base": "stochastic_trend", "stationary": False, "found": {"mean_shift": 1}, "seasonal_periods": [12],
                       "gate_fired": False, "gate_score": 0.12, "seconds": 0.4},
            "values": None}
    body.update(changes)
    return body


def test_ratings(client, monkeypatch, tmp_path):
    # with no place to keep them, the page asks for none
    page = client.get("/").text
    assert client.get("/api/info").json()["ratings"] is False and demo.RATINGS_NOTE not in page and "<!--ratings-note-->" not in page
    assert 'id="rate" hidden' in page and page.count('name="wrong"') == 6 and 'id="rate-series">' in page          # the box of the series starts empty
    assert 'id="rate-parts"' in page and 'id="rate-parts"' in client.get("/tr").text
    assert client.post("/api/rate", json=rating()).status_code == 503

    store = demo.ratings.Store(path=str(tmp_path / "ratings.db"))
    monkeypatch.setattr(demo, "RATINGS", store)
    assert client.get("/api/info").json()["ratings"] is True and demo.RATINGS_NOTE in client.get("/").text
    assert client.post("/api/rate", json=rating()).status_code == 204
    (row,) = store.rows(series=True)
    assert (row["id"], row["result_stars"], row["site_stars"], row["wrong"], row["note"]) == ("0123456789abcdef-0001", 2, 5, ["base", "place"], "the shift is later")
    assert row["summary"]["base"] == "stochastic_trend" and row["summary"]["found"] == {"mean_shift": 1} and row["summary"]["seasonal_periods"] == [12]
    assert row["lang"] == "en" and row["version"] == demo.tsdetect.__version__ and row["series"] is None and row["with_series"] is False
    assert set(row) == set(demo.ratings.COLUMNS) | {"with_series"}                     # nothing about the visitor: no address, no browser
    assert "testclient" not in str(row) and "127.0.0.1" not in str(row)

    # the same rating again replaces what it said; a series that was sent stays when a later message comes without it
    values = [float(v) for v in DATA["series_1"][:120]]
    assert client.post("/api/rate", json=rating(result=1, values=values)).status_code == 204
    assert client.post("/api/rate", json=rating(result=3, site=None, wrong=[], note="")).status_code == 204
    (row,) = store.rows(series=True)
    assert (row["result_stars"], row["site_stars"], row["wrong"], row["note"]) == (3, None, None, None) and row["series"] == values and row["created"] <= row["updated"]
    assert client.post("/api/rate", json=rating(id="0123456789abcdef-0002", result=None, site=4, answer=None)).status_code == 204
    assert store.summary()["ratings"] == 2 and store.summary()["mean_of_the_page"] == 4.0 and store.summary()["with_series"] == 1
    # a series can come with any mark, also with a result that was right
    assert client.post("/api/rate", json=rating(id="0123456789abcdef-0005", result=5, site=None, wrong=[], note="all of it is right", values=values)).status_code == 204
    right = [item for item in store.rows(series=True) if item["id"].endswith("5")][0]
    assert (right["result_stars"], right["wrong"], right["note"], right["series"]) == (5, None, "all of it is right", values)
    store.remove("0123456789abcdef-0005")
    assert [item["id"][-1] for item in store.rows()] == ["2", "1"] and "series" not in store.rows()[0]

    # what is not a rating is refused, and nothing of it is written
    for wrong in (rating(result=None, site=None), rating(id="short"), rating(id="0123456789abcdef; DROP"), rating(result=0), rating(site=6),
                  rating(result=2.5), rating(note="x" * 501), rating(wrong=["everything"]), rating(lang="de"),
                  rating(values=[1.0] * (demo.MIN_POINTS - 1)), rating(values=[1.0] * 10001), rating(values=["a"] * 100),
                  rating(answer=dict(rating()["answer"], found={"no_such_event": 1})), rating(answer=dict(rating()["answer"], gate="open"))):
        assert client.post("/api/rate", json=dict(wrong, id=wrong["id"] if wrong["id"] != rating()["id"] else "0123456789abcdef-0009")).status_code == 422, wrong
    assert store.summary()["ratings"] == 2

    # a day takes so many ratings and so many series; a rating that is already there can still be changed
    monkeypatch.setattr(demo, "RATINGS", demo.ratings.Store(path=str(tmp_path / "ratings.db"), per_day=2, series_per_day=1))
    assert client.post("/api/rate", json=rating(id="0123456789abcdef-0003")).status_code == 429
    assert client.post("/api/rate", json=rating(id="0123456789abcdef-0002", result=None, site=5, answer=None)).status_code == 204
    assert client.post("/api/rate", json=rating(id="0123456789abcdef-0002", result=2, values=values)).status_code == 429
    assert client.post("/api/rate", json=rating(result=2, values=values)).status_code == 204          # its series is there already
    assert store.summary()["ratings"] == 2 and store.summary()["with_series"] == 1

    # a store that cannot be reached is said so, and the rest of the page goes on
    monkeypatch.setattr(demo, "RATINGS", demo.ratings.Store(path=str(tmp_path / "no" / "such" / "folder" / "ratings.db")))
    assert client.post("/api/rate", json=rating()).status_code == 503 and client.get("/healthz").status_code == 200

    # ratings count as requests of the page
    monkeypatch.setattr(demo, "RATINGS", store)
    monkeypatch.setenv("TSDETECT_DEMO_RATE", "2")
    demo.LIMITER.seen.clear()
    assert [client.post("/api/rate", json=rating()).status_code for _ in range(3)] == [204, 204, 429]


def test_ratings_are_read_with_the_key(client, monkeypatch, tmp_path):
    store, key = demo.ratings.Store(path=str(tmp_path / "ratings.db")), "k" * 40
    monkeypatch.setattr(demo, "RATINGS", store)
    values = [float(v) for v in DATA["series_1"][:120]]
    assert client.post("/api/rate", json=rating(values=values)).status_code == 204
    # without a key on the page, and with a wrong or a short one, the address does not exist
    assert client.get("/api/ratings", headers={"Authorization": "Bearer " + key}).status_code == 404
    monkeypatch.setenv("TSDETECT_DEMO_RATINGS_KEY", "short")
    assert client.get("/api/ratings", headers={"Authorization": "Bearer short"}).status_code == 404
    monkeypatch.setenv("TSDETECT_DEMO_RATINGS_KEY", key)
    for wrong in ({}, {"Authorization": key}, {"Authorization": "Bearer " + key[:-1]}, {"Authorization": "Bearer " + key + "k"}, {"Authorization": "bearer " + key}):
        assert client.get("/api/ratings?rows=5&series=true", headers=wrong).status_code == 404, wrong
    assert client.get(f"/api/ratings?key={key}").status_code == 404                     # the key is never taken from the address
    answer = client.get("/api/ratings", headers={"Authorization": "Bearer " + key})
    assert answer.status_code == 200 and answer.headers["cache-control"] == "no-store"
    assert answer.json()["summary"]["ratings"] == 1 and answer.json()["rows"] == []
    (row,) = client.get("/api/ratings?rows=5", headers={"Authorization": "Bearer " + key}).json()["rows"]
    assert row["result_stars"] == 2 and row["with_series"] is True and "series" not in row
    (row,) = client.get("/api/ratings?rows=5&series=true", headers={"Authorization": "Bearer " + key}).json()["rows"]
    assert row["series"] == values
    # one rating is taken out, with the key only
    assert client.delete("/api/ratings/" + rating()["id"]).status_code == 404 and store.summary()["ratings"] == 1
    assert client.delete("/api/ratings/" + rating()["id"], headers={"Authorization": "Bearer " + key}).status_code == 204
    assert store.summary()["ratings"] == 0
    assert client.delete("/api/ratings/no-such-rating-0000", headers={"Authorization": "Bearer " + key}).status_code == 204
    monkeypatch.setattr(demo, "RATINGS", None)
    assert client.get("/api/ratings", headers={"Authorization": "Bearer " + key}).status_code == 404
    assert client.delete("/api/ratings/" + rating()["id"], headers={"Authorization": "Bearer " + key}).status_code == 404


def test_ratings_come_from_the_settings(monkeypatch, tmp_path):
    assert demo.ratings.Store.from_environment() is None
    monkeypatch.setenv("TSDETECT_DEMO_RATINGS", str(tmp_path / "r.db"))
    assert demo.ratings.Store.from_environment().path == str(tmp_path / "r.db")
    monkeypatch.setenv("DATABASE_URL", "postgresql://someone:secret@db.example.org:5432/ratings")
    assert demo.ratings.Store.from_environment().address.startswith("postgresql://") and demo.ratings.Store.from_environment().path is None
    monkeypatch.setenv("DATABASE_URL", "mysql://elsewhere")
    assert demo.ratings.Store.from_environment().address is None


def skeleton(text, without=None):
    """What holds a page together: its tags with their ids, classes, names and values, in order; not its words."""
    from html.parser import HTMLParser
    words = {"lang", "hreflang", "aria-label", "title", "placeholder", "content"}
    found = []

    class Reader(HTMLParser):
        def handle_starttag(self, tag, attributes):
            kept = {name: value for name, value in attributes if name not in words}
            if without and kept.get("src") == without:
                return
            if kept.get("id") == "lang":
                kept.pop("href")
            found.append((tag, tuple(sorted(kept.items(), key=lambda item: item[0]))))

    Reader().feed(text)
    return found


def test_turkish_page(client, monkeypatch, tmp_path):
    """The page in Turkish: the same page at /tr, with its own words and its own address."""
    english, turkish = client.get("/"), client.get("/tr")
    assert turkish.status_code == 200 and '<html lang="tr">' in turkish.text and "<h1>Bu zaman serisinde ne var?</h1>" in turkish.text
    assert "style=" not in turkish.text and "<script>" not in turkish.text
    assert turkish.headers["content-security-policy"] == english.headers["content-security-policy"]
    files = [(ROOT / "demo" / "static" / name).read_text(encoding="utf-8") for name in ("index.html", "index.tr.html")]
    assert len(skeleton(files[0])) > 300 and skeleton(files[1], without="static/tr.js") == skeleton(files[0])
    assert turkish.text.index('src="static/tr.js"') < turkish.text.index('src="static/app.js"') and "static/tr.js" not in english.text
    assert client.get("/static/tr.js").status_code == 200 and client.head("/tr").status_code == 200
    assert client.get("/tr", headers={"If-None-Match": turkish.headers["etag"]}).status_code == 304
    # each page says where it is and where the other one is
    for page, path in ((english, "/"), (turkish, "/tr")):
        assert f'<link rel="canonical" href="http://testserver{path}">' in page.text
        for language, other in (("en", "/"), ("tr", "/tr"), ("x-default", "/")):
            assert f'<link rel="alternate" hreflang="{language}" href="http://testserver{other}">' in page.text
    assert 'href="tr" hreflang="tr" lang="tr"><span class="lang-name">Türkçe</span>' in english.text
    assert 'href="./" hreflang="en" lang="en"><span class="lang-name">English</span>' in turkish.text
    assert '"inLanguage": "tr"' in turkish.text and '"url": "http://testserver/tr"' in turkish.text and '"inLanguage": "en"' in english.text
    assert "Değişim noktası tespiti" in turkish.text and "Change point detection" in english.text and "Change point detection" not in turkish.text
    assert 'property="og:locale" content="tr_TR"' in turkish.text and 'property="og:locale" content="en_US"' in english.text
    slash = client.get("/tr/?example=2&gate=off", follow_redirects=False)
    assert slash.status_code == 301 and slash.headers["location"] == "/tr?example=2&gate=off"
    listed = client.get("/sitemap.xml").text
    assert "<loc>http://testserver/</loc>" in listed and "<loc>http://testserver/tr</loc>" in listed and listed.count('hreflang="tr" href="http://testserver/tr"') == 2
    # what the server writes into the page is in the language of the page
    assert demo.PAGES["tr"]["ratings"] not in turkish.text and "<!--" not in turkish.text
    monkeypatch.setattr(demo, "RATINGS", demo.ratings.Store(path=str(tmp_path / "ratings.db")))
    monkeypatch.setenv("TSDETECT_DEMO_ANALYTICS", "0123456789abcdef0123456789abcdef")
    english, turkish = client.get("/"), client.get("/tr")
    assert demo.PAGES["tr"]["ratings"] in turkish.text and demo.PAGES["tr"]["visits"] in turkish.text and demo.RATINGS_NOTE not in turkish.text
    assert demo.RATINGS_NOTE in english.text and demo.VISITS_NOTE in english.text and demo.PAGES["tr"]["visits"] not in english.text
    assert "static.cloudflareinsights.com" in turkish.headers["content-security-policy"] and "beacon.min.js" in turkish.text


def test_every_word_has_its_turkish():
    """Every word that the page's code asks for is in the Turkish table, and the table holds nothing else."""
    import re
    code = (ROOT / "demo" / "static" / "app.js").read_text(encoding="utf-8")
    table = (ROOT / "demo" / "static" / "tr.js").read_text(encoding="utf-8")
    asked = set(re.findall(r'\bt\("([a-z0-9.]+)"', code)) | set(re.findall(r'\bwords\("([a-z]+)"', code)) | {"server"}
    held = re.findall(r'^    "([a-z0-9.]+)":', table, flags=re.M)
    assert len(asked) > 120 and len(held) == len(set(held)) and asked == set(held), (sorted(asked - set(held)), sorted(set(held) - asked))


def test_what_the_server_says_has_its_turkish():
    """The messages with which the server refuses a series, a file or a rating are matched by a line of the Turkish table."""
    import re
    table = (ROOT / "demo" / "static" / "tr.js").read_text(encoding="utf-8")
    lines = [re.compile(source) for source in re.findall(r"^      \[/(\^.+?\$)/, ", table, flags=re.M)]
    server = (ROOT / "demo" / "app.py").read_text(encoding="utf-8")
    reader = (ROOT / "demo" / "read_file.py").read_text(encoding="utf-8")
    said = re.findall(r'HTTPException\(\d+, f?"([^"]+)"', server) + re.findall(r'Unreadable\(f?"([^"]+)"\)', reader) + re.findall(r'"error": f?"([^"]+)"', reader)
    said = {re.sub(r"\{[^{}]*\}", "12", re.sub(r"\{'more than ' if more else ''\}", "", message)) for message in said}
    said -= {"Not Found", "The ratings could not be read.", "The rating could not be removed."}          # the last two are for who holds the key
    assert len(lines) >= 25 and len(said) >= 20
    for message in sorted(said):
        assert any(line.match(message) for line in lines), message
    assert any(line.match("The file has more than 10,000 rows; this page accepts series of 50 to 10,000 values.") for line in lines)
    assert any(line.match("Sheet “prices”, the first of 3 sheets.") for line in lines)


def test_examples_are_kept(client):
    """The answer of an example is computed once for each set of choices; a series that a visitor brings is never kept."""
    demo.ANSWERS.kept.clear()
    x = client.get("/api/examples/8").json()["values"]
    first = client.post("/api/predict", json={"values": x})
    again = client.post("/api/predict", json={"values": x})
    assert "x-answer" not in first.headers and again.headers["x-answer"] == "kept" and again.content == first.content
    assert first.json()["name"] == "Point anomaly" and first.headers["content-type"] == "application/json"
    assert "x-answer" not in client.post("/api/predict", json={"values": x, "gate": "off"}).headers          # other choices, another answer
    assert client.post("/api/predict", json={"values": x, "gate": "off"}).headers["x-answer"] == "kept"
    own = x[:-1]
    assert all("x-answer" not in client.post("/api/predict", json={"values": own}).headers for _ in range(2))
    assert sorted(demo.ANSWERS.kept) == [(8, True, "default", "unet", False), (8, True, "off", "unet", False)]
    demo.ANSWERS.kept.clear()
    demo.warm([7])                                                # what the page does for all ten when it starts
    assert list(demo.ANSWERS.kept) == [(7, True, "default", "unet", False)]
    assert client.post("/api/predict", json={"values": client.get("/api/examples/7").json()["values"]}).headers["x-answer"] == "kept"
    demo.ANSWERS.kept.clear()


@pytest.mark.parametrize("j", [1, 5, 6])
def test_answer_is_the_detector(client, j):
    x = DATA[f"series_{j}"]
    body = client.post("/api/predict", json={"values": x.tolist()}).json()
    detector = demo.MODELS.get()
    expected = detector.predict(x)
    assert (body["base"], body["stationary"], body["seasonal_periods"]) == (expected.base, expected.stationary, expected.seasonal_periods)
    assert spans(body["events"]) == spans(expected.events)
    assert list(body["probabilities"]) == list(EVENT_TYPES) and body["length"] == len(x)
    assert np.allclose([body["probabilities"][name] for name in EVENT_TYPES], expected.event_probabilities, atol=6e-4)
    assert body["thresholds"] == {name: round(value, 3) for name, value in zip(EVENT_TYPES, detector.thresholds)}
    assert body["gate_threshold"] == 0.95 and body["gate_fired"] is False
    if expected.seasonal_periods:
        assert np.allclose(body["adjusted"], expected.series, rtol=1e-5, atol=1e-9)
    else:
        assert body["adjusted"] is None


def test_series_name(client):
    """On a stationary base a series is named by what it carries; "stationary" alone means that nothing was found."""
    def name(base, events=(), periods=()):
        return demo.series_name(base, set(events), list(periods))

    assert name("stationary") == "Stationary"
    assert name("stationary", ["mean_shift"]) == "Mean shift"
    assert name("stationary", ["point_anomaly", "mean_shift", "point_anomaly"]) == "Mean shift + point anomaly"
    assert name("stationary", periods=[12]) == "Seasonal cycle"
    assert name("stationary", ["point_anomaly"], [7, 52]) == "Seasonal cycle + point anomaly"
    assert name("stochastic_trend") == "Stochastic trend"
    assert name("deterministic_trend", ["trend_shift", CONTEXTUAL], [7]) == "Deterministic trend + seasonal cycle + trend shift + contextual anomaly"
    # series 1 is a random walk with one mean shift, series 8 a stationary base with outliers
    names = [client.post("/api/predict", json={"values": DATA[f"series_{j}"].tolist()}).json()["name"] for j in (1, 8)]
    assert names == ["Stochastic trend + mean shift", "Point anomaly"]
    assert [item["name"] for item in client.get("/api/info").json()["examples"]][5:9] == [
        "Seasonal cycle + point anomaly", "Mean shift", "Seasonal cycle", "Point anomaly"]


def test_choices(client):
    x = DATA["series_4"]
    body = client.post("/api/predict", json={"values": x.tolist(), "events": "cnn_bilstm", "contextual": True, "gate": "off",
                                             "deseasonalize": False}).json()
    expected = demo.MODELS.get().predict(x, deseasonalize=False, gate_threshold=None, events="cnn_bilstm", contextual=True)
    assert body["event_source"] == "cnn_bilstm" and spans(body["events"]) == spans(expected.events)
    assert list(body["probabilities"]) == list(EVENT_TYPES) + [CONTEXTUAL] and body["thresholds"][CONTEXTUAL] is None
    assert body["thresholds"]["mean_shift"] == 0.98 and body["gate_threshold"] is None and body["seasonal_periods"] == []
    stationary = client.post("/api/predict", json={"values": DATA["series_0"].tolist(), "gate": "balanced"}).json()
    assert stationary["stationary"] and stationary["gate_fired"] and stationary["gate_threshold"] == 0.48 and stationary["events"] == []


def test_limits(client, monkeypatch):
    def answer(values, **more):
        return client.post("/api/predict", json={"values": values, **more})
    assert answer([0.0, 1.0] * 20).status_code == 422                       # too short
    assert answer([1.5] * 60).status_code == 422                            # a constant
    assert answer([0.0, 1.0] * 30, events="lstm").status_code == 422        # unknown choice
    assert client.post("/api/predict", content='{"values": [1, NaN' + ", 2" * 60 + "]}",
                       headers={"Content-Type": "application/json"}).status_code == 422
    monkeypatch.setenv("TSDETECT_DEMO_MAX_POINTS", "100")
    assert "50 to 100" in answer([0.0, 1.0] * 60).json()["detail"]
    assert client.post("/api/predict", content=b"x" * (demo.MAX_BODY + 1)).status_code == 413
    monkeypatch.setenv("TSDETECT_DEMO_RATE", "2")
    demo.LIMITER.seen.clear()
    assert [answer([1.0]).status_code for _ in range(3)] == [422, 422, 429]


def test_busy(client, monkeypatch):
    monkeypatch.setattr(demo.MODELS, "line", [demo.Job() for _ in range(4)])
    assert client.post("/api/predict", json={"values": DATA["series_0"].tolist()}).status_code == 503


def test_steps_are_told():
    """The detector of the page names its steps in the order it takes them, and answers as the package does."""
    import tsdetect
    told = []
    watched = demo.Watched(lambda stage, part=None: told.append((stage, part)))
    x = DATA["series_4"]
    mine = watched.predict(x, events="cnn_bilstm", contextual=True)
    stages = [stage for k, (stage, _) in enumerate(told) if k == 0 or told[k - 1][0] != stage]
    assert stages == ["seasonality", "networks", "gate", "event_models", "contextual"]
    assert [part for stage, part in told if stage == "networks"] == [(k, 5) for k in range(1, 6)]
    assert [part for stage, part in told if stage == "event_models"] == [(k, 5) for k in range(1, 6)]
    theirs = tsdetect.Detector().predict(x, events="cnn_bilstm", contextual=True)
    assert (mine.base, mine.seasonal_periods, spans(mine.events)) == (theirs.base, theirs.seasonal_periods, spans(theirs.events))
    assert mine.gate_score == theirs.gate_score and np.array_equal(mine.event_probabilities, theirs.event_probabilities)
    told.clear()
    watched.predict(x, deseasonalize=False)
    assert {stage for stage, _ in told} == {"networks", "gate"}


def waits(check, seconds=30):
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = check()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError("nothing happened in time")


def test_line_and_stop(client):
    """Series wait in the order they came; the page hears how many are ahead, and a series that is given up
    leaves the line, or ends at the next step when the networks already have it."""
    import threading
    import tsdetect.seasonality
    demo.MODELS.get()
    assert tsdetect.seasonality._fit_arma_candidate.watched          # the seasonality step asks between two fits
    demo.ANSWERS.kept.clear()
    answers = {}

    def send(ticket, values):
        answers[ticket] = client.post("/api/predict", json={"values": values}, headers={"X-Ticket": ticket})

    def where(ticket):
        return client.get("/api/progress/" + ticket).json()

    first, second = "ticket-" + "a" * 16, "ticket-" + "b" * 16
    assert where(first) == {"stage": "unknown"} and where("no") == {"stage": "unknown"}
    held = demo.Job()
    with demo.MODELS.turn:
        demo.MODELS.busy = held                                  # another series is being read
    own = DATA["series_1"].tolist()[:-1]                         # not an example: nothing of it is kept
    threads = [threading.Thread(target=send, args=(first, own))]
    threads[0].start()
    assert waits(lambda: where(first) == {"stage": "waiting", "ahead": 1})
    threads.append(threading.Thread(target=send, args=(second, own)))
    threads[1].start()
    assert waits(lambda: where(second) == {"stage": "waiting", "ahead": 2})
    assert client.post("/api/stop/" + second).status_code == 204     # given up while it waits
    threads[1].join(30)
    assert answers[second].status_code == 409 and where(second) == {"stage": "unknown"}
    assert where(first) == {"stage": "waiting", "ahead": 1}
    with demo.MODELS.turn:
        demo.MODELS.busy = None
        demo.MODELS.turn.notify_all()
    threads[0].join(120)
    assert answers[first].status_code == 200 and "x-answer" not in answers[first].headers
    assert where(first) == {"stage": "unknown"} and demo.MODELS.busy is None and not demo.MODELS.line and not demo.MODELS.jobs

    long = DATA["series_6"].tolist()[:-1]                        # 2,435 points: seconds in the seasonality step
    third = "ticket-" + "c" * 16
    thread = threading.Thread(target=send, args=(third, long))
    thread.start()
    assert waits(lambda: where(third).get("stage") == "seasonality")
    client.post("/api/stop/" + third)                            # given up while the networks have it
    thread.join(120)
    assert answers[third].status_code == 409 and answers[third].json()["detail"] == "The analysis was stopped."
    assert demo.MODELS.busy is None and not demo.MODELS.jobs
    assert client.post("/api/predict", json={"values": own}).status_code == 200      # the line goes on


def upload(client, name, data):
    return client.post("/api/read", params={"name": name}, content=data, headers={"Content-Type": "application/octet-stream"})


def column(answer, name):
    assert answer.status_code == 200, answer.text
    return next(item for item in answer.json()["columns"] if item["name"] == name)


def test_read_numpy(client):
    x = DATA["series_1"]
    packed = io.BytesIO()
    np.savez_compressed(packed, values=x, pair=np.stack([x, -x]), names=np.array(["a", "b"]))
    answer = upload(client, "series.npz", packed.getvalue())
    assert [item["name"] for item in answer.json()["columns"]] == ["values", "pair[0]", "pair[1]"] and answer.json()["prefer"] == "first"
    assert np.allclose(column(answer, "values")["values"], x, rtol=1e-9) and np.allclose(column(answer, "pair[1]")["values"], -x, rtol=1e-9)
    plain = io.BytesIO()
    np.save(plain, x.astype(np.float32))
    assert np.allclose(column(upload(client, "SERIES.NPY", plain.getvalue()), "array")["values"], x, rtol=1e-6)
    body = client.post("/api/predict", json={"values": column(answer, "values")["values"]}).json()
    assert (body["base"], body["events"][0]["type"]) == ("stochastic_trend", "mean_shift")


def test_read_workbooks(client):
    openpyxl = pytest.importorskip("openpyxl")
    x = DATA["series_1"]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "data"
    sheet.append(["row", "value", "comment"])
    for j, value in enumerate(x):
        sheet.append([j, float(value) if j != 7 else "n/a", "ok"])
    book.create_sheet("other")
    packed = io.BytesIO()
    book.save(packed)
    answer = upload(client, "series.xlsx", packed.getvalue())
    assert [item["name"] for item in answer.json()["columns"]] == ["row", "value"] and "first of 2 sheets" in answer.json()["note"]
    found = column(answer, "value")
    assert found["skipped"] == 1 and np.allclose(found["values"], np.delete(x, 7), rtol=1e-9)
    pytest.importorskip("xlrd")
    old = upload(client, "series.xls", (ROOT / "tests" / "data" / "series.xls").read_bytes())
    assert np.allclose(column(old, "value")["values"], x, rtol=1e-9) and old.json()["prefer"] == "last"


def test_read_parquet(client):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet
    x = DATA["series_1"]
    table = pyarrow.table({"t": np.arange(len(x)), "value": x, "label": ["a"] * len(x)})
    packed = io.BytesIO()
    pyarrow.parquet.write_table(table, packed)
    answer = upload(client, "series.parquet", packed.getvalue())
    assert [item["name"] for item in answer.json()["columns"]] == ["t", "value"]
    assert np.allclose(column(answer, "value")["values"], x, rtol=1e-9)
    long = io.BytesIO()
    pyarrow.parquet.write_table(pyarrow.table({"value": np.zeros(10_001)}), long)
    assert "10,001 rows" in upload(client, "long.parquet", long.getvalue()).json()["detail"]


def test_numbers_with_marks_between_thousands():
    """A cell of text is read as a number also when it is written as 1.234,5 or 1,234.5."""
    as_number = load("read_file").as_number
    cells = ["1.234,5", "1,234.5", "-12.345,67", "1.234.567", "1,234,567", "1,5", "1.234", "1,234", "12,3,4", "1.23.4", "n/a"]
    assert [as_number(cell) for cell in cells] == [1234.5, 1234.5, -12345.67, 1234567.0, 1234567.0, 1.5, 1.234, 1.234, None, None, None]


def test_read_limits(client):
    def refused(name, data, code=422):
        answer = upload(client, name, data)
        assert answer.status_code == code, answer.text
        return answer.json()["detail"]
    assert "not read here" in refused("series.pdf", b"1 2 3") and "not read here" in refused("", b"1 2 3")
    assert "empty" in refused("series.npz", b"")
    assert "damaged" in refused("series.xlsx", b"not a workbook") and "damaged" in refused("series.npz", b"not an archive")
    assert "could not be read" in refused("../../series.parquet", b"not a table")
    assert refused("series.npy", b"x" * (demo.MAX_UPLOAD + 1), 413)
    bomb = io.BytesIO()
    np.savez_compressed(bomb, values=np.zeros(9_000_000))             # 72 MB of zeros in a few kilobytes
    assert len(bomb.getvalue()) < 200_000 and "too large when unpacked" in refused("series.npz", bomb.getvalue())
    objects = io.BytesIO()
    np.savez(objects, values=np.array([{"a": 1}], dtype=object))      # would need pickle
    assert "No column of numbers" in refused("series.npz", objects.getvalue())
    long = io.BytesIO()
    np.save(long, np.zeros(10_001))
    assert "10,001 rows" in refused("series.npy", long.getvalue())
