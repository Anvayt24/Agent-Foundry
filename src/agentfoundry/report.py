"""Builds one self-contained HTML page: the comparison, the pass/fail grid, and every trace."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .bench import Row, advice, read_rows, summarise
from .trace import read_trace

LONGEST = 1500  # characters of any one text kept in the page


def _short(event: dict) -> dict:
    return {k: v[:LONGEST] + " [cut]" if isinstance(v, str) and len(v) > LONGEST else v
            for k, v in event.items()}


def write_report(source: Path) -> Path:
    """`source` is a bench folder, or a single trace file."""
    rows: list[Row] = []
    if source.is_dir():
        rows = read_rows(source / "results.jsonl")
        if not rows:
            raise FileNotFoundError(f"no results.jsonl in {source}")
        traces = {r["trace"]: read_trace(source / r["trace"]) for r in rows}
        out = source / "report.html"
    else:
        traces = {source.name: read_trace(source)}
        out = source.with_suffix(".html")
    probe = source / "probe.json"
    models = sorted({e["model"] for t in traces.values() for e in t if e["kind"] == "llm_call"})
    data = {
        "models": models, "rows": rows, "advice": advice(rows) if rows else "",
        "stats": [{**asdict(s), "rate": s.rate} for s in summarise(rows)] if rows else [],
        "probe": json.loads(probe.read_text(encoding="utf-8")) if probe.is_file() else [],
        "traces": {name: [_short(e) for e in events] for name, events in traces.items()},
    }
    page = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # cannot close the script tag
    out.write_text(page.replace("__DATA__", blob), encoding="utf-8")
    return out
