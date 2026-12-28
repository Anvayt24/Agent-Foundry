"""Run every task through every topology, grade it, and say what the numbers support."""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import count
from pathlib import Path
from typing import Any

from .config import Settings
from .llm import LLM, ModelUnavailable
from .roles import Kit, Result, Subtask, Verdict
from .session import open_kit
from .suite import Suite, Task
from .topologies import run, workers
from .trace import Trace

Row = dict[str, Any]


async def bench(suite: Suite, topologies: list[str], repeats: int, settings: Settings, llm: LLM,
                out: Path, report: Callable[[Row], None] = lambda row: None) -> list[Row]:
    """Results are appended as they finish, so an interrupted bench picks up where it stopped."""
    log = out / "results.jsonl"
    _set_aside_old_results(out, _fingerprint(suite, settings))
    rows = read_rows(log)
    finished = {(r["topology"], r["task"], r["repeat"]) for r in rows}
    for repeat in range(repeats):
        for task in suite.tasks:
            for topology in topologies:
                if (topology, task.id, repeat) in finished:
                    continue
                name = f"{task.id}.{topology}.{repeat}"
                trace = Trace(out / "traces" / f"{name}.jsonl", topology=topology, task=task.id,
                              request=task.prompt)
                row = await run_task(suite, task, topology, settings, llm, trace)
                row |= {"repeat": repeat, "trace": f"traces/{name}.jsonl"}
                rows.append(row)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                report(row)
    return rows


def read_rows(log: Path) -> list[Row]:
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _calls(trace: Trace) -> list[dict[str, Any]]:
    return [{k: e[k] for k in ("tool", "arguments", "result", "ok")} for e in trace.of("tool_call")]


def _fingerprint(suite: Suite, settings: Settings) -> str:
    """The agent, the model and the architectures: if any of these change, old results do not count."""
    code = b"".join((Path(__file__).parent / f).read_bytes().replace(b"\r\n", b"\n")
                    for f in ("agent.py", "roles.py", "topologies.py"))
    # How long to wait for a reply changes nothing the agent does, so it may be changed halfway.
    same = replace(settings, api_key="", home=Path(), timeout=0.0)
    return sha256(f"{suite.fingerprint()} {same}".encode() + code).hexdigest()[:16]


def _set_aside_old_results(out: Path, mark: str) -> None:
    stamp = out / "bench.txt"
    if (out / "results.jsonl").exists() and not (stamp.exists() and stamp.read_text(encoding="utf-8") == mark):
        old = next(p for n in count(1) if not (p := out.with_name(f"{out.name}-old{n}")).exists())
        out.rename(old)
        print(f"The agent, model or code changed since the last bench, so this one starts again.\n"
              f"The old results are in {old}\n", file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    stamp.write_text(mark, encoding="utf-8")


async def run_task(suite: Suite, task: Task, topology: str, settings: Settings, llm: LLM, trace: Trace) -> Row:
    """One task, one architecture, a fresh copy of everything, and a grade."""
    settings = suite.settings(settings)
    waited = getattr(llm, "waited", 0.0)
    async with suite.fresh_files() as workspace:
        async with open_kit(settings, llm, workspace, trace, suite=suite,
                            workers=workers(topology, settings)) as kit:
            outcome = await run(topology, task.prompt, kit)
        if outcome.unavailable:
            raise ModelUnavailable(outcome.error)
        # The tools are closed by now, so whatever they changed is on disk for the check to see.
        problems = [outcome.error] if outcome.error else await suite.grade(
            task, outcome.answer, workspace, _calls(trace))
    waited = round(getattr(llm, "waited", 0.0) - waited, 1)
    return {"topology": topology, "task": task.id, "kind": task.kind, "ok": not problems, "problems": problems,
            "complete": outcome.complete, "answer": outcome.answer, "waited": waited, **trace.summary()}


# ---- what the numbers support ----

def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate. Unlike the usual formula it is sane for small samples."""
    if not total:
        return 0.0, 1.0
    p, d = passed / total, 1 + z * z / total
    middle = (p + z * z / (2 * total)) / d
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def mcnemar(a: dict[tuple, bool], b: dict[tuple, bool]) -> float:
    """Exact paired test: the chance of a split this lopsided if a and b were equally good."""
    pairs = [(a[k], b[k]) for k in a.keys() & b.keys()]
    only_a, only_b = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
    n = only_a + only_b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


@dataclass
class Stats:
    topology: str
    passed: int
    total: int
    low: float
    high: float
    tokens: float
    seconds: float
    llm_calls: float

    @property
    def rate(self) -> float:
        return self.passed / self.total


def summarise(rows: list[Row]) -> list[Stats]:
    out = []
    for name in dict.fromkeys(r["topology"] for r in rows):
        mine = [r for r in rows if r["topology"] == name]
        passed = sum(r["ok"] for r in mine)
        out.append(Stats(name, passed, len(mine), *wilson(passed, len(mine)),
                         statistics.mean(r["tokens_in"] + r["tokens_out"] for r in mine),
                         statistics.median(r["seconds"] for r in mine),
                         statistics.mean(r["llm_calls"] for r in mine)))
    return out


def advice(rows: list[Row]) -> str:
    """Name the cheapest topology that the best one does not measurably beat."""
    stats = summarise(rows)
    if len(stats) < 2:
        return "Only one topology was run, so there is nothing to compare."
    passes = {s.topology: {(r["task"], r["repeat"]): r["ok"] for r in rows if r["topology"] == s.topology}
              for s in stats}
    best = max(stats, key=lambda s: (s.rate, -s.tokens))
    rivals = [s for s in stats if mcnemar(passes[best.topology], passes[s.topology]) >= 0.05]
    pick = min(rivals, key=lambda s: s.tokens)
    if not best.passed:
        return "Nothing passed. Check the model with `foundry doctor`, and the answers in the runs below."
    if min(s.total for s in stats) < 6:  # below this no result, however lopsided, reaches 95%
        return (f"Too few runs to choose: {best.total} per topology. {best.topology} passed "
                f"{best.passed}/{best.total}. Add tasks or repeats.")
    dearest = max(stats, key=lambda s: s.tokens)
    text = f"Use {pick.topology}: {pick.passed}/{pick.total} passed at {pick.tokens:,.0f} tokens per task."
    if pick is not best:
        text += (f" {best.topology} scored higher ({best.passed}/{best.total}), but on this many runs "
                 "that gap could be chance. Add tasks or repeats to settle it.")
    if dearest is not pick and pick.tokens:
        text += f" {dearest.topology} used {dearest.tokens / pick.tokens:.1f}x the tokens."
    if any(r.get("waited") for r in rows):
        text += (" Times include waiting for the provider (rate limits, or calls it did not answer), "
                 "so do not compare them.")
    if best.rate <= 0.5:
        return ("No topology did more than half the jobs, so work on the agent's rules, tools or model first. "
                f"If you had to choose now: {text[0].lower()}{text[1:]}")
    return text


# ---- does the verifier verify? ----

def corrupt(answer: str, task: Task) -> str | None:
    """Swap one graded value for a believable wrong one. None if the answer has no value to swap."""
    for value in task.contains:
        match = re.search(re.escape(value), answer, re.IGNORECASE)
        if not match:
            continue
        digit = re.search(r"\d", value)
        if digit:
            at = digit.start()
            wrong = value[:at] + str((int(value[at]) + 3) % 9 + 1) + value[at + 1:]
        else:
            wrong = {"yes": "no", "no": "yes"}.get(value.lower(), "Morgan Reyes")
        if wrong.lower() != value.lower():
            return re.sub(re.escape(value), wrong, answer, flags=re.IGNORECASE)
    return None


async def probe(suite: Suite, settings: Settings, llm: LLM, out: Path,
                report: Callable[[Row], None] = lambda row: None) -> list[Row]:
    """Show the verifier each right answer, then the same answer with one value made wrong.

    The grader confirms the first is right and the second is wrong, so both labels are known.
    """
    rows = []
    settings = suite.settings(settings)
    for task in suite.tasks:
        async with suite.fresh_files() as workspace:
            trace = Trace(out / "traces" / f"{task.id}.probe.jsonl", topology="probe", task=task.id,
                          request=task.prompt)
            async with open_kit(settings, llm, workspace, trace, suite=suite) as kit:
                result = await kit.work(Subtask("1", task.prompt), {})
                wrong = corrupt(result.text, task)
                usable = (wrong and task.problems(wrong, workspace)
                          and not await suite.grade(task, result.text, workspace, _calls(trace)))
                if usable:
                    good, bad = await _judge(kit, result, result.text), await _judge(kit, result, wrong)
                    rows.append({"task": task.id, "accepted_right": good.ok, "caught_wrong": not bad.ok,
                                 "wrong_answer": wrong, "reason_right": good.reason, "reason_wrong": bad.reason})
                else:
                    rows.append({"task": task.id, "skipped": "no right answer with a value that could be changed"})
        report(rows[-1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


async def _judge(kit: Kit, result: Result, text: str) -> Verdict:
    return await kit.verify(Result(result.subtask, text, result.evidence))
