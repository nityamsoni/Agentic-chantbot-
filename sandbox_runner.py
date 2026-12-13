"""Child process for data_analysis.run_sandboxed. Reads one JSON request on stdin.

Started as ``python -I sandbox_runner.py`` with an empty environment and a temp working
directory. The code it runs was already checked by data_analysis.validate_code; this
process adds OS limits, disables sockets and file opening, and exposes only a small
set of builtins. It prints exactly one line starting with @@RESULT@@.
"""

import json
import sys

MARK = "@@RESULT@@"


def emit(payload):
    sys.__stdout__.write(MARK + json.dumps(payload, default=str) + "\n")
    sys.__stdout__.flush()


def apply_limits(request, after_imports=False):
    """CPU limit first; memory limit after the heavy imports (pyarrow reserves lots of address space)."""
    try:
        import resource  # POSIX only
    except ImportError:
        return
    if not after_imports:
        cpu = int(request.get("cpu_seconds", 21))
        limits = [(resource.RLIMIT_CPU, cpu)]
    else:
        base = 0
        try:
            with open("/proc/self/statm") as handle:  # Linux: current address-space size in pages
                base = int(handle.read().split()[0]) * resource.getpagesize()
        except (OSError, ValueError, IndexError):
            pass
        limits = [(resource.RLIMIT_AS, base + int(request.get("memory_mb", 1536)) * 1024 * 1024)]
        limits.append((resource.RLIMIT_FSIZE, 0))  # cannot write any file
    for limit, value in limits:
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass


def blocked(*args, **kwargs):
    raise PermissionError("File and network access are disabled in the sandbox.")


SAFE_BUILTINS = {name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
                 for name in (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset",
    "int", "isinstance", "len", "list", "map", "max", "min", "pow", "print", "range", "repr", "reversed",
    "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "ValueError", "KeyError", "TypeError",
    "IndexError", "ZeroDivisionError", "Exception", "True", "False", "None")}


def frame_payload(pd, frame, ui_rows, model_rows):
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [" ".join(str(part) for part in col if str(part)) for col in frame.columns]
    frame.columns = [str(c) for c in frame.columns]
    total = int(frame.shape[0])
    split = json.loads(frame.head(ui_rows).to_json(orient="split", date_format="iso", default_handler=str))
    text = frame.head(model_rows).to_string(max_colwidth=60, max_cols=30)
    if total > model_rows:
        text += f"\n... ({total} rows in total, first {model_rows} shown)"
    return {"text": text, "shape": [total, int(frame.shape[1])],
            "table": {"columns": split["columns"], "rows": split["data"], "total_rows": total}}


def main():
    request = json.loads(sys.stdin.read())
    apply_limits(request)
    import ast
    import builtins
    import contextlib
    import datetime
    import io
    import math
    import socket
    import statistics

    import numpy as np
    import pandas as pd

    df = pd.read_parquet(request["data_path"])
    apply_limits(request, after_imports=True)
    # From here on, no sockets and no opening files.
    for name in ("socket", "create_connection", "getaddrinfo", "socketpair", "fromfd"):
        setattr(socket, name, blocked)
    builtins.open = blocked
    io.open = blocked

    tree = ast.parse(request["code"], mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        tree.body[-1] = ast.copy_location(
            ast.Assign(targets=[ast.Name(id="result", ctx=ast.Store())], value=last.value), last)
        ast.fix_missing_locations(tree)
    namespace = {"__builtins__": SAFE_BUILTINS, "df": df, "pd": pd, "np": np, "math": math,
                 "statistics": statistics, "datetime": datetime, "result": None, "chart": None}
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            exec(compile(tree, "<analysis>", "exec"), namespace)  # noqa: S102 - validated, isolated process
    except Exception as error:  # noqa: BLE001 - report every user-code error to the model
        emit({"error": f"{type(error).__name__}: {str(error)[:600]}", "stdout": captured.getvalue()[:2000]})
        return
    stdout = captured.getvalue()[:4000]
    result = namespace.get("result")
    chart = namespace.get("chart")
    chart = chart if isinstance(chart, dict) else None
    ui_rows, model_rows = int(request.get("ui_rows", 500)), int(request.get("model_rows", 25))
    if isinstance(result, pd.Series):
        result = result.to_frame(name=str(result.name) if result.name is not None else "value")
    if isinstance(result, pd.DataFrame):
        payload = frame_payload(pd, result, ui_rows, model_rows)
    elif result is None:
        payload = {"text": "No result value. End the code with an expression or set result = ...", "shape": None}
    elif isinstance(result, (dict, list, tuple)):
        payload = {"text": json.dumps(result, default=str)[:6000], "shape": None}
    else:
        if isinstance(result, np.generic):
            result = result.item()
        payload = {"text": str(result)[:6000], "shape": None}
    emit({**payload, "stdout": stdout, "chart": chart})


if __name__ == "__main__":
    try:
        main()
    except MemoryError:
        emit({"error": "Out of memory. Work on fewer rows or aggregate first."})
    except Exception as error:  # noqa: BLE001
        emit({"error": f"Sandbox failure: {type(error).__name__}: {str(error)[:300]}"})
