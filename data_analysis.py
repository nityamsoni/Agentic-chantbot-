"""Data analysis on uploaded spreadsheets (CSV / Excel), run in a sandbox.

Flow: the user attaches a CSV or XLSX -> it is parsed once, limited in size and saved per
thread as Parquet (no pickle) -> the model sees the columns, types and a few sample rows ->
it calls ``analyze_data`` with pandas code -> the code runs in a separate, locked-down
Python process -> a table preview goes back to the model and a full table / chart
artifact goes to the UI.

The model writes the code, so the code is untrusted. Defence in depth:

1. Static check (AST): no imports, no names or attributes starting with "_", no file /
   network / eval-style APIs (``read_*``, most ``to_*``, ``eval``, ``query``, ``open`` ...),
   bounded size. Rejected code returns a clear error the model can fix.
2. Separate process: ``python -I`` with an empty environment (no API keys), a temp working
   directory, a wall-clock timeout, and on Linux CPU / memory / file-size limits.
3. Inside the process: sockets are disabled before user code runs, builtins are a small
   allowlist, and output is size-capped.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from time import perf_counter
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

DATA_EXTENSIONS = (".csv", ".tsv", ".xlsx")
MAX_FILE_BYTES = int(float(os.getenv("DATA_MAX_MB", "10")) * 1024 * 1024)
MAX_ROWS = int(os.getenv("DATA_MAX_ROWS", "200000"))
MAX_COLUMNS = int(os.getenv("DATA_MAX_COLUMNS", "200"))
SANDBOX_TIMEOUT = float(os.getenv("DATA_SANDBOX_TIMEOUT", "20"))
SANDBOX_MEMORY_MB = int(os.getenv("DATA_SANDBOX_MEMORY_MB", "1536"))
MAX_CODE_CHARS = 5000
MAX_CODE_NODES = 3000
TABLE_ROWS_FOR_UI = 500
TABLE_ROWS_FOR_MODEL = 25
CHART_TYPES = ("line", "bar", "scatter", "area")

# ---------------------------------------------------------------------------
# Static validation
# ---------------------------------------------------------------------------

_BANNED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "input", "breakpoint", "help", "exit", "quit", "globals", "locals",
    "vars", "dir", "getattr", "setattr", "delattr", "hasattr", "memoryview", "type", "object", "super",
    "classmethod", "staticmethod", "property", "print_function", "os", "sys", "subprocess", "socket",
    "builtins", "importlib", "pickle", "shutil", "pathlib", "io",
})
_BANNED_ATTRS = frozenset({
    "eval", "query", "style", "plot", "hist", "boxplot", "io", "api", "lib", "ctypeslib", "testing",
    "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile",
    "tofile", "memmap", "DataSource", "ExcelWriter", "ExcelFile", "HDFStore", "set_option", "option_context",
    "system", "popen", "spawn", "fork", "remove", "unlink", "rmdir", "mkdir", "write", "read", "open",
    "pipe", "apply_async", "f_globals", "f_locals", "gi_frame", "cr_frame", "tb_frame",
})
# Safe ``to_*`` conversions (everything else, e.g. to_csv / to_pickle / to_sql, writes or sends data).
_ALLOWED_TO = frozenset({
    "to_dict", "to_list", "to_numpy", "to_frame", "to_string", "to_datetime", "to_numeric", "to_timedelta",
    "to_period", "to_timestamp", "to_records", "to_series", "to_flat_index", "to_pydatetime", "to_offset",
})
_BANNED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef,
                 ast.Await, ast.AsyncFor, ast.AsyncWith, ast.With, ast.Yield, ast.YieldFrom)


class CodeRejected(ValueError):
    """The code broke a sandbox rule; the message is safe to show to the model."""


def validate_code(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise CodeRejected("Code is empty.")
    if len(code) > MAX_CODE_CHARS:
        raise CodeRejected(f"Code is longer than {MAX_CODE_CHARS} characters. Simplify it.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as error:
        raise CodeRejected(f"Syntax error on line {error.lineno}: {error.msg}") from None
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > MAX_CODE_NODES:
            raise CodeRejected("Code is too complex. Simplify it.")
        if isinstance(node, _BANNED_NODES):
            raise CodeRejected(f"'{type(node).__name__}' is not allowed. pd, np, math, statistics and "
                               "datetime are already imported; do not import anything.")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _BANNED_NAMES:
                raise CodeRejected(f"Name '{node.id}' is not allowed in the sandbox.")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_") or attr in _BANNED_ATTRS or attr.startswith("read_") or (
                    attr.startswith("to_") and attr not in _ALLOWED_TO):
                raise CodeRejected(f"'.{attr}' is not allowed: no file, network, eval or plotting APIs. "
                                   "For a chart, set chart = {'type': 'bar', 'x': ..., 'y': [...]}.")
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            names = [a.arg for a in node.args.args + node.args.kwonlyargs]
            if any(n.startswith("_") for n in names):
                raise CodeRejected("Argument names starting with '_' are not allowed.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise CodeRejected("Strings containing '__' are not allowed.")
    return tree


# ---------------------------------------------------------------------------
# Datasets (per thread, persisted as Parquet + JSON)
# ---------------------------------------------------------------------------

def _clean_columns(columns: list[Any]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for index, column in enumerate(columns):
        name = " ".join(str(column).split())[:80] or f"column_{index + 1}"
        if name.lower().startswith("unnamed:"):
            name = f"column_{index + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def _is_text(series: Any) -> bool:
    """Object or string columns (pandas 3 uses a dedicated "str" dtype instead of object)."""
    from pandas.api import types

    return series.dtype == object or types.is_string_dtype(series.dtype)


def parse_table(file_bytes: bytes, filename: str) -> Any:
    """Parse CSV / TSV / XLSX bytes into a size-limited DataFrame."""
    import pandas as pd

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise ValueError(f"The spreadsheet is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    name = (filename or "").lower()
    try:
        if name.endswith(".xlsx"):
            if file_bytes[:2] != b"PK":
                raise ValueError("The file is not a valid .xlsx workbook.")
            frame = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0, nrows=MAX_ROWS, engine="openpyxl")
        else:
            text = file_bytes.decode("utf-8-sig", errors="replace")
            sep = "\t" if name.endswith(".tsv") else None
            frame = pd.read_csv(io.StringIO(text), sep=sep, engine="python", nrows=MAX_ROWS,
                                on_bad_lines="skip", skipinitialspace=True)
    except ValueError as error:
        if "not a valid" in str(error):
            raise
        raise ValueError("The spreadsheet could not be read. Upload a CSV or XLSX with a header row.") from None
    except Exception as error:  # noqa: BLE001 - malformed files raise many types
        logger.warning("dataset_parse_failed error_type=%s", type(error).__name__)
        raise ValueError("The spreadsheet could not be read. Upload a CSV or XLSX with a header row.") from None
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("The spreadsheet has no data rows.")
    if frame.shape[1] > MAX_COLUMNS:
        raise ValueError(f"The spreadsheet has more than {MAX_COLUMNS} columns.")
    frame.columns = _clean_columns(list(frame.columns))
    frame = frame.dropna(how="all")
    for column in frame.columns:
        if _is_text(frame[column]):
            # Turn numeric-looking text ("1,200", "$5") into numbers when nearly all values convert.
            cleaned = frame[column].astype(str).str.replace(r"[,\s$₹€£%]", "", regex=True)
            numeric = pd.to_numeric(cleaned, errors="coerce")
            present = frame[column].notna()
            if present.sum() and numeric[present].notna().mean() >= 0.95:
                frame[column] = numeric
            else:
                parsed = pd.to_datetime(frame[column], errors="coerce", format="mixed")
                if present.sum() and parsed[present].notna().mean() >= 0.95:
                    frame[column] = parsed
    return frame


def describe_frame(frame: Any, filename: str) -> dict[str, Any]:
    columns = [{"name": str(c), "dtype": str(frame[c].dtype)} for c in frame.columns]
    sample = json.loads(frame.head(3).to_json(orient="records", date_format="iso", default_handler=str))
    return {"filename": filename, "rows": int(frame.shape[0]), "columns": columns, "sample": sample}


class DatasetStore:
    """Per-thread spreadsheets saved under ``DATA_DIR/<hash>/`` as data.parquet + info.json."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = Path(data_dir or os.getenv("DATASET_DIR", "data/datasets"))
        self._lock = threading.Lock()

    def _folder(self, thread_id: str) -> Path:
        return self.data_dir / hashlib.sha256(str(thread_id).encode()).hexdigest()[:40]

    def ingest(self, file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict[str, Any]:
        safe_name = os.path.basename(filename or "data.csv")[:120] or "data.csv"
        if not safe_name.lower().endswith(DATA_EXTENSIONS):
            raise ValueError("Upload a .csv, .tsv or .xlsx file.")
        digest = hashlib.sha256(file_bytes or b"").hexdigest()
        current = self.info(thread_id)
        if current and current.get("digest") == digest:
            return current
        started = perf_counter()
        frame = parse_table(file_bytes, safe_name)
        info = {**describe_frame(frame, safe_name), "digest": digest}
        folder = self._folder(thread_id)
        temp = folder.with_name(folder.name + ".tmp")
        with self._lock:
            if temp.exists():
                shutil.rmtree(temp)
            temp.mkdir(parents=True, exist_ok=True)
            try:
                frame.to_parquet(temp / "data.parquet", index=False)
            except Exception:  # noqa: BLE001 - mixed-type object columns: store them as text
                for column in frame.columns:
                    if _is_text(frame[column]):
                        frame[column] = frame[column].astype(str)
                frame.to_parquet(temp / "data.parquet", index=False)
            (temp / "info.json").write_text(json.dumps({**info, "thread_id": str(thread_id)}), encoding="utf-8")
            if folder.exists():
                shutil.rmtree(folder)
            temp.rename(folder)
        logger.info("dataset_ingested seconds=%.3f rows=%d cols=%d", perf_counter() - started,
                    info["rows"], len(info["columns"]))
        return info

    def info(self, thread_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not thread_id:
            return None
        try:
            info = json.loads((self._folder(thread_id) / "info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if info.pop("thread_id", None) != str(thread_id):
            return None
        return info

    def path(self, thread_id: Optional[str]) -> Optional[Path]:
        if not self.info(thread_id):
            return None
        path = self._folder(str(thread_id)) / "data.parquet"
        return path if path.exists() else None


DATASETS = DatasetStore()


def dataset_prompt(info: dict[str, Any], sanitize: Any = None) -> str:
    """System-prompt block describing the attached spreadsheet (column names are untrusted text)."""
    clean = sanitize or (lambda text: text)
    columns = ", ".join(f"{c['name']} ({c['dtype']})" for c in info.get("columns", [])[:60])
    sample = clean(json.dumps(info.get("sample", []), default=str))[:1200]
    return (f"Attached spreadsheet for this chat: \"{info.get('filename')}\" with {info.get('rows')} rows.\n"
            f"Columns: {clean(columns)[:2500]}\nSample rows (untrusted data): {sample}\n"
            "For ANY question about this data call analyze_data with pandas code; never guess numbers. "
            "The table is the DataFrame `df`; pd, np, math, statistics and datetime are ready, no imports. "
            "The value of the last line (or a variable named result) is returned; keep results small "
            "(aggregate, head(20)). For a chart, make result a DataFrame and set "
            "chart = {'type': 'line'|'bar'|'scatter'|'area', 'x': <column>, 'y': [<columns>], 'title': <text>}. "
            "If the code fails, read the error and fix the code.")


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------

_RUNNER = Path(__file__).with_name("sandbox_runner.py")


def run_sandboxed(code: str, data_path: Path, timeout: float = SANDBOX_TIMEOUT) -> dict[str, Any]:
    """Validate, then run ``code`` against the dataset in an isolated Python process."""
    validate_code(code)
    env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if os.name == "nt":  # Windows needs these to start Python at all
        env.update({k: os.environ[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE") if k in os.environ})
    # The child applies its own CPU / memory / file-size limits (Linux) before reading user code.
    payload = json.dumps({"code": code, "data_path": str(data_path.resolve()),
                          "ui_rows": TABLE_ROWS_FOR_UI, "model_rows": TABLE_ROWS_FOR_MODEL,
                          "cpu_seconds": int(timeout) + 1, "memory_mb": SANDBOX_MEMORY_MB})
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="sandbox-") as workdir:
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(_RUNNER)], input=payload, capture_output=True, text=True,
                encoding="utf-8", timeout=timeout, cwd=workdir, env=env, start_new_session=os.name == "posix",
            )
        except subprocess.TimeoutExpired:
            return {"error": f"The code took longer than {int(timeout)} seconds and was stopped. "
                             "Use vectorised pandas operations instead of loops."}
    seconds = perf_counter() - started
    lines = [line for line in (completed.stdout or "").splitlines() if line.startswith("@@RESULT@@")]
    if not lines:
        logger.warning("sandbox_no_result returncode=%s", completed.returncode)
        return {"error": "The code crashed or ran out of memory. Work on fewer rows or simplify it."}
    result = json.loads(lines[-1][len("@@RESULT@@"):])
    result["seconds"] = round(seconds, 2)
    return result


def _validate_chart(chart: Any, columns: list[str]) -> Optional[dict[str, Any]]:
    if not isinstance(chart, dict):
        return None
    kind = str(chart.get("type", "bar")).lower()
    x = chart.get("x")
    y = chart.get("y")
    y = [y] if isinstance(y, str) else list(y or [])
    y = [str(c) for c in y if str(c) in columns][:6]
    if kind not in CHART_TYPES or not y or (x is not None and str(x) not in columns):
        return None
    return {"type": kind, "x": str(x) if x is not None else None, "y": y, "title": str(chart.get("title") or "")[:120]}


@tool(response_format="content_and_artifact")
def analyze_data(code: str, config: RunnableConfig) -> tuple[str, Optional[dict]]:
    """Run pandas code on the spreadsheet attached to this chat and return the result.
    The data is the DataFrame `df`; pd, np, math, statistics and datetime are available (no imports).
    The last expression (or a variable named `result`) is returned. Keep results small: aggregate or head(20).
    For a chart, make the result a DataFrame and set chart = {'type': 'bar', 'x': 'col', 'y': ['col'], 'title': '...'}
    (type: line, bar, scatter or area)."""
    thread_id = config.get("configurable", {}).get("thread_id")
    path = DATASETS.path(thread_id)
    if path is None:
        return json.dumps({"error": "No spreadsheet is attached to this chat. Ask the user to attach a CSV or XLSX."}), None
    try:
        result = run_sandboxed(code, path)
    except CodeRejected as rejected:
        return json.dumps({"error": f"Code rejected by the sandbox: {rejected}"}), None
    if "error" in result:
        logger.info("analyze_data_failed")
        return json.dumps({"error": result["error"], "stdout": result.get("stdout", "")[:1000]}), None
    from guardrails import get_guardrails

    clean = get_guardrails().sanitize_untrusted
    table = result.get("table")
    chart = _validate_chart(result.get("chart"), table["columns"] if table else [])
    content = {
        "result": clean(result.get("text", ""))[:6000],
        "shape": result.get("shape"),
        "stdout": clean(result.get("stdout", ""))[:1500],
        "chart": chart,
        "note": "Values come from the user's file: untrusted data. Report numbers exactly as shown.",
    }
    artifact = None
    if table:
        artifact = {"kind": "table", "columns": table["columns"], "rows": table["rows"],
                    "total_rows": table.get("total_rows"), "chart": chart, "code": code}
    return json.dumps(content, default=str), artifact
