"""Where the ratings of the demo page are kept, and a way to read them.

A rating is what a visitor chose to say about one result: up to two marks from 1 to 5 (the result, the page), what was
wrong, a note, a summary of the answer it is about, and the series itself only when the visitor ticked the box that sends
it. No address and no name of a browser is stored.

    TSDETECT_DEMO_RATINGS    a file: the ratings are kept there with SQLite
    DATABASE_URL             a PostgreSQL address: the ratings are kept in that database (needs the psycopg package)

With neither set the page does not ask for ratings.

    python demo/ratings.py                     # how many ratings there are, and their means
    python demo/ratings.py --rows 20           # the latest rows, without the series
    python demo/ratings.py --export out.jsonl  # every row as a line of JSON, with the series that were sent
    python demo/ratings.py --remove ID         # take one rating out

These read the store that the two settings name. To read the ratings of a page that runs elsewhere, give its address:
the page answers at /api/ratings to who sends the secret that it was started with (TSDETECT_DEMO_RATINGS_KEY, which
this script takes from the same setting).

    python demo/ratings.py --site https://www.ts-detect.com --rows 20
"""
import argparse
import json
import os
import sqlite3
import threading
import urllib.parse
import urllib.request
from datetime import datetime, timezone

COLUMNS = ("id", "created", "updated", "result_stars", "site_stars", "wrong", "note", "summary", "lang", "version", "series")
TABLE = """CREATE TABLE IF NOT EXISTS ratings (id TEXT PRIMARY KEY, created TEXT NOT NULL, updated TEXT NOT NULL,
    result_stars INTEGER, site_stars INTEGER, wrong TEXT, note TEXT, summary TEXT, lang TEXT, version TEXT, series TEXT)"""
# The same rating sent again replaces what it said before. A series that was sent once stays, also when a later message of
# the same rating comes without it.
WRITE = """INSERT INTO ratings (id, created, updated, result_stars, site_stars, wrong, note, summary, lang, version, series)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (id) DO UPDATE SET updated = excluded.updated, result_stars = excluded.result_stars,
    site_stars = excluded.site_stars, wrong = excluded.wrong, note = excluded.note, summary = excluded.summary,
    lang = excluded.lang, version = excluded.version, series = COALESCE(excluded.series, ratings.series)"""


class Full(Exception):
    """As many ratings, or as many series, as one day takes."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Store:
    """The table of ratings, in a SQLite file or in a PostgreSQL database. Every call opens the store and closes it:
    ratings are rare, and nothing is held while there are none."""

    def __init__(self, path=None, address=None, per_day=2000, series_per_day=200):
        self.path, self.address = path, address
        self.per_day, self.series_per_day = per_day, series_per_day
        self.ready = False
        self.lock = threading.Lock()

    @classmethod
    def from_environment(cls):
        """The store that the settings name, or None when they name none."""
        address, path = os.environ.get("DATABASE_URL", "").strip(), os.environ.get("TSDETECT_DEMO_RATINGS", "").strip()
        if address.startswith(("postgres://", "postgresql://")):
            return cls(address=address)
        return cls(path=path) if path else None

    def run(self, statement, values=(), fetch=False):
        if self.address:
            import psycopg
            connection, statement = psycopg.connect(self.address, connect_timeout=5), statement.replace("?", "%s")
        else:
            connection = sqlite3.connect(self.path, timeout=5)
        try:
            cursor = connection.cursor()
            if not self.ready:
                with self.lock:
                    cursor.execute(TABLE)
                    self.ready = True
            cursor.execute(statement, tuple(values))
            rows = cursor.fetchall() if fetch else None
            connection.commit()
            return rows
        except Exception:
            self.ready = False          # the table is looked for again at the next call: the store may have been set up anew
            raise
        finally:
            connection.close()

    def save(self, record):
        """Writes one rating. `record` holds the columns but the two times; `wrong` and `summary` are given as objects,
        `series` as a list of numbers or None."""
        known = self.run("SELECT series IS NOT NULL FROM ratings WHERE id = ?", (record["id"],), fetch=True)
        today = now()[:10]
        ratings, series = self.run("SELECT COUNT(*), COUNT(series) FROM ratings WHERE created >= ?", (today,), fetch=True)[0]
        if not known and ratings >= self.per_day:
            raise Full("ratings")
        if record.get("series") is not None and not (known and known[0][0]) and series >= self.series_per_day:
            raise Full("series")
        as_text = lambda value: None if value is None else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        moment = now()
        self.run(WRITE, (record["id"], moment, moment, record.get("result_stars"), record.get("site_stars"),
                         as_text(record.get("wrong")), record.get("note") or None, as_text(record.get("summary")),
                         record.get("lang"), record.get("version"), as_text(record.get("series"))))

    def remove(self, name):
        self.run("DELETE FROM ratings WHERE id = ?", (name,))

    def rows(self, count=None, series=False):
        """The rows as dictionaries, the latest first."""
        names = [name for name in COLUMNS if series or name != "series"]
        found = self.run("SELECT " + ", ".join(names) + ", series IS NOT NULL FROM ratings ORDER BY updated DESC"
                         + (" LIMIT " + str(int(count)) if count else ""), fetch=True)
        out = []
        for row in found:
            item = dict(zip(names, row))
            for name in ("wrong", "summary", "series"):
                if item.get(name) is not None:
                    item[name] = json.loads(item[name])
            item["with_series"] = bool(row[-1])
            out.append(item)
        return out

    def summary(self):
        row = self.run("SELECT COUNT(*), COUNT(result_stars), AVG(result_stars), COUNT(site_stars), AVG(site_stars), COUNT(series), "
                       "MIN(created), MAX(updated) FROM ratings", fetch=True)[0]
        names = ("ratings", "of_the_result", "mean_of_the_result", "of_the_page", "mean_of_the_page", "with_series", "first", "latest")
        return {name: (round(float(value), 2) if name.startswith("mean") and value is not None else value) for name, value in zip(names, row)}


class Site:
    """The ratings of a page that runs elsewhere, read at its /api/ratings with the secret of that page."""

    def __init__(self, address, key):
        self.address, self.key = address.rstrip("/"), key

    def read(self, rows=0, series=False):
        request = urllib.request.Request(f"{self.address}/api/ratings?rows={int(rows)}&series={'true' if series else 'false'}",
                                         headers={"Authorization": "Bearer " + self.key, "User-Agent": "tsdetect-ratings"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def summary(self):
        return self.read()["summary"]

    def remove(self, name):
        request = urllib.request.Request(f"{self.address}/api/ratings/{urllib.parse.quote(name, safe='')}", method="DELETE",
                                         headers={"Authorization": "Bearer " + self.key, "User-Agent": "tsdetect-ratings"})
        urllib.request.urlopen(request, timeout=60).close()

    def rows(self, count=None, series=False):
        return self.read(count or 100000, series)["rows"]


def main():
    parser = argparse.ArgumentParser(description="The ratings of the ts-detection demo page")
    parser.add_argument("--rows", type=int, help="print the latest rows, without the series")
    parser.add_argument("--export", help="write every row to this file, one line of JSON each, with the series that were sent")
    parser.add_argument("--remove", metavar="ID", help="take one rating out of the store")
    parser.add_argument("--site", help="address of a page that runs elsewhere; its secret is taken from TSDETECT_DEMO_RATINGS_KEY")
    arguments = parser.parse_args()
    if arguments.site:
        key = os.environ.get("TSDETECT_DEMO_RATINGS_KEY", "").strip()
        if not key:
            raise SystemExit("Set TSDETECT_DEMO_RATINGS_KEY to the secret of that page.")
        store = Site(arguments.site, key)
    else:
        store = Store.from_environment()
    if store is None:
        raise SystemExit("Set DATABASE_URL or TSDETECT_DEMO_RATINGS to say where the ratings are, or give --site.")
    if arguments.remove:
        store.remove(arguments.remove)
    print(json.dumps(store.summary(), indent=2))
    if arguments.rows:
        for row in store.rows(arguments.rows):
            print(json.dumps(row, ensure_ascii=False))
    if arguments.export:
        rows = store.rows(series=True)
        with open(arguments.export, "w", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{len(rows)} rows -> {arguments.export}")


if __name__ == "__main__":
    main()
