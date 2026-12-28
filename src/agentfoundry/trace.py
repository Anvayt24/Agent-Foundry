"""Every model call, tool call and message between agents, as one JSONL file per run."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Trace:
    def __init__(self, path: Path | None = None, **header: Any):
        self.events: list[dict[str, Any]] = []
        self.path = path
        self._start = time.perf_counter()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        self.add("run_start", "user", **header)

    def restart_clock(self) -> None:
        """Called when the agents start, so time spent starting tool servers is not counted."""
        self._start = time.perf_counter()

    def now(self) -> float:
        return round(time.perf_counter() - self._start, 3)

    def add(self, kind: str, agent: str, **data: Any) -> None:
        event = {"t": self.now(), "kind": kind, "agent": agent, **data}
        self.events.append(event)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]

    def summary(self) -> dict[str, Any]:
        calls = self.of("llm_call")
        return {
            "seconds": self.events[-1]["t"],
            "llm_calls": len(calls),
            "tokens_in": sum(c["tokens_in"] for c in calls),
            "tokens_out": sum(c["tokens_out"] for c in calls),
            "tool_calls": len(self.of("tool_call")),
            "messages": len(self.of("message")),
            "rejections": sum(not v["ok"] for v in self.of("verdict")),
        }


def read_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
