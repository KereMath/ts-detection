"""Reads one uploaded table and prints its numeric columns as JSON.

    python -I read_file.py <kind> <shortest series> <longest series>        the file comes on standard input

Kinds: xlsx, xls, parquet, npz, npy. Text files are read in the browser and never reach this script.

app.py runs this in a process of its own, with limits on memory and CPU time where the system has them, so a file
that is damaged, slow to read or huge when unpacked cannot take the page down. Nothing is written to disk.
"""
import io
import json
import math
import re
import sys
import zipfile

UNPACKED = 64_000_000          # bytes a zipped file may hold when unpacked
COLUMNS = 12                   # numeric columns that are sent back
WIDTH = 64                     # columns of a sheet that are looked at
NUMBER = re.compile(r"^[-+]?(\d+([.,]\d*)?|[.,]\d+)([eE][-+]?\d+)?$")
# A number written with a mark between its thousands: 1.234,5 and 1.234.567 (point), 1,234.5 and 1,234,567 (comma).
# 1.234 and 1,234 alone are not among them: there the mark is read as the decimal mark.
POINT_GROUPS = re.compile(r"^[-+]?\d{1,3}(\.\d{3})+,\d+$|^[-+]?\d{1,3}(\.\d{3}){2,}$")
COMMA_GROUPS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+\.\d+$|^[-+]?\d{1,3}(,\d{3}){2,}$")
LABELS = {"xlsx": "an Excel workbook", "xls": "an Excel workbook", "parquet": "a Parquet file", "npz": "a NumPy archive",
          "npy": "a NumPy array"}
NEEDS = {"xlsx": "openpyxl", "xls": "xlrd", "parquet": "pyarrow"}


class Unreadable(Exception):
    """The file cannot be used; the message is shown on the page."""


def limit_process():
    try:
        import resource
    except ImportError:                  # Windows
        return
    for what, value in ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_CPU, 30)):
        try:
            resource.setrlimit(what, (value, value))
        except (ValueError, OSError):
            pass


def check_zip(data):
    try:
        members = zipfile.ZipFile(io.BytesIO(data)).infolist()
    except zipfile.BadZipFile:
        raise Unreadable("The file is damaged or is not what its name says.") from None
    if len(members) > 2000 or sum(member.file_size for member in members) > UNPACKED:
        raise Unreadable("The file is too large when unpacked.")


def too_long(count, low, high, more=False):
    return Unreadable(f"The file has {'more than ' if more else ''}{count:,} rows; this page accepts series of {low} to {high:,} values.")


def as_number(cell):
    """A cell as a finite float, or None."""
    if cell is None or isinstance(cell, bool) or type(cell).__name__ == "bool_":
        return None
    if isinstance(cell, str):
        text = cell.strip()
        if POINT_GROUPS.match(text):
            text = text.replace(".", "")
        elif COMMA_GROUPS.match(text):
            text = text.replace(",", "")
        elif not NUMBER.match(text):
            return None
        cell = text.replace(",", ".")
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def is_empty(cell):
    return cell is None or (isinstance(cell, str) and not cell.strip()) or (isinstance(cell, float) and cell != cell)


def column(name, cells):
    """A column of cells as {name, values, skipped}, or None when it is not a column of numbers.
    `skipped` counts the cells between the first and the last number that are not numbers."""
    numbers = [as_number(cell) for cell in cells]
    filled = [j for j, cell in enumerate(cells) if not is_empty(cell)]
    found = [j for j, value in enumerate(numbers) if value is not None]
    if not found or len(found) < 0.9 * len(filled):
        return None
    inside = found[-1] - found[0] + 1
    return {"name": str(name)[:60], "values": [float(f"{numbers[j]:.10g}") for j in found], "skipped": inside - len(found)}


def answer(columns, low, high, note=None, prefer="last"):
    """What goes back to the page. `prefer` says which column the page starts with: in a table the series is
    usually the last column, in a NumPy archive the first array."""
    columns = [item for item in columns if item]
    if not columns:
        raise Unreadable("No column of numbers was found in the file.")
    fitting = [item for item in columns if len(item["values"]) <= high]
    if not fitting:
        raise too_long(len(columns[0]["values"]), low, high)
    return {"columns": fitting[:COLUMNS], "more": max(0, len(fitting) - COLUMNS), "note": note, "prefer": prefer}


def excel(engine):
    def read(data, low, high):
        import pandas
        if engine == "openpyxl":
            check_zip(data)
        book = pandas.ExcelFile(io.BytesIO(data), engine=engine)
        frame = book.parse(0, header=None, nrows=high + 2)
        if len(frame) >= high + 2:
            raise too_long(high, low, high, more=True)
        rows = frame.iloc[:, :WIDTH].to_numpy(dtype=object).tolist()
        if not rows:
            raise Unreadable("The first sheet of the workbook is empty.")
        header = any(isinstance(cell, str) and cell.strip() and as_number(cell) is None for cell in rows[0])
        names = [str(cell).strip() if header and not is_empty(cell) else f"column {j + 1}" for j, cell in enumerate(rows[0])]
        body = rows[1:] if header else rows
        sheets = book.sheet_names
        note = f"Sheet “{str(sheets[0])[:40]}”" + (f", the first of {len(sheets)} sheets." if len(sheets) > 1 else ".")
        return answer([column(name, [row[j] for row in body]) for j, name in enumerate(names)], low, high, note)
    return read


def parquet(data, low, high):
    import pyarrow
    import pyarrow.parquet
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    file = pyarrow.parquet.ParquetFile(io.BytesIO(data))
    meta = file.metadata
    if meta.num_rows > high:
        raise too_long(meta.num_rows, low, high)
    if sum(meta.row_group(j).total_byte_size for j in range(meta.num_row_groups)) > UNPACKED:
        raise Unreadable("The file is too large when unpacked.")
    kinds = pyarrow.types
    names = [field.name for field in file.schema_arrow
             if (kinds.is_integer(field.type) or kinds.is_floating(field.type) or kinds.is_decimal(field.type))
             and not field.name.startswith("__index_level_")]
    if not names:
        raise Unreadable("No column of numbers was found in the file.")
    table = file.read(columns=names[:WIDTH], use_threads=False)
    columns = [column(name, table.column(name).cast(pyarrow.float64()).to_numpy().tolist()) for name in table.column_names]
    return answer(columns, low, high)


def numpy_file(kind):
    def read(data, low, high):
        import numpy
        if kind == "npz":
            check_zip(data)
        loaded = numpy.load(io.BytesIO(data), allow_pickle=False)
        names = ["array"] if isinstance(loaded, numpy.ndarray) else list(loaded.files)[:WIDTH]
        columns = []
        for name in names:
            try:
                array = loaded if isinstance(loaded, numpy.ndarray) else loaded[name]
            except ValueError:               # an array of objects: it would need pickle, which is never used here
                continue
            array = numpy.squeeze(array)
            if array.dtype.kind not in "iuf" or array.ndim not in (1, 2) or array.size == 0:
                continue
            if array.ndim == 1:
                columns.append(column(name, array.tolist()))
                continue
            if array.shape[0] < array.shape[1]:          # the longer side is time
                array = array.T
            if array.shape[0] > high:
                raise too_long(array.shape[0], low, high)
            for j in range(min(array.shape[1], WIDTH)):
                columns.append(column(f"{name}[{j}]", array[:, j].tolist()))
        return answer(columns, low, high, prefer="first")
    return read


READERS = {"xlsx": excel("openpyxl"), "xls": excel("xlrd"), "parquet": parquet, "npz": numpy_file("npz"), "npy": numpy_file("npy")}


def main():
    kind, low, high = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    limit_process()
    data = sys.stdin.buffer.read()
    try:
        out = READERS[kind](data, low, high)
    except Unreadable as problem:
        out = {"error": str(problem)}
    except ImportError:
        out = {"error": f"Reading {LABELS[kind]} needs the {NEEDS.get(kind, 'numpy')} package on the server."}
    except MemoryError:
        out = {"error": "The file is too large to read."}
    except Exception:                        # whatever the reading library raises for a damaged file
        out = {"error": f"The file could not be read as {LABELS[kind]}."}
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
