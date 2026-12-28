"""The `foundry` command."""
from __future__ import annotations

import argparse
import asyncio
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from . import __version__
from .bench import advice, bench, probe, run_task, summarise
from .config import Settings
from .llm import Cassette, ChatClient, LLMError, ModelUnavailable
from .report import write_report
from .session import embedder, open_kit
from .store import Store
from .suite import STARTER, Suite, Task, load_suite
from .tools import ToolError
from .topologies import TOPOLOGIES
from .trace import Trace

DEMO = Path(__file__).parent / "starter" / "demo.jsonl"


class LiveTrace(Trace):
    """A trace that also prints one line per event, so you can watch the agents work."""

    def add(self, kind, agent, **data):
        super().add(kind, agent, **data)
        line = {
            "plan": lambda: "plan: " + " | ".join(s["task"] for s in data["subtasks"]),
            "tool_call": lambda: (f"{data['tool']}({data['arguments']})" + (" -> " if data["ok"] else " -> ERROR ")
                                  + " ".join(data["result"].split())[:70]),
            "message": lambda: f"-> {data['to']}: {data['type']} (subtask {data['task_id']})",
            "verdict": lambda: ("accepted" if data["ok"] else "REJECTED") + f": {data['reason']}",
        }.get(kind)
        if line:
            print(f"  {self.now():7.1f}s  {agent:<10}{line()[:190]}", flush=True)


def pick(suite: Suite, ids: str) -> list[Task]:
    wanted = ids.split(",")
    if unknown := set(wanted) - {t.id for t in suite.tasks}:
        raise ValueError(f"no task called {', '.join(sorted(unknown))}. "
                         f"Choose from {', '.join(t.id for t in suite.tasks)}")
    return [t for t in suite.tasks if t.id in wanted]


async def cmd_try(args, settings: Settings) -> int:
    """One task, one topology, every step shown. The same path as bench, so what works here works there."""
    suite = load_suite(args.agent)
    task = pick(suite, args.task)[0] if args.task else suite.tasks[0]
    path = settings.home / "try" / suite.root.name / f"{datetime.now():%Y%m%d-%H%M%S}-{task.id}-{args.topology}.jsonl"
    print(f"{task.id}, {args.topology}: {task.prompt}\n")
    llm = ChatClient(settings)
    try:
        row = await run_task(suite, task, args.topology, settings, llm,
                             LiveTrace(path, topology=args.topology, task=task.id, request=task.prompt))
    finally:
        await llm.aclose()
    print(f"\n{row['answer'] or '(no answer)'}\n")
    print("PASS" if row["ok"] else "FAIL: " + "; ".join(row["problems"]))
    print(f"{row['seconds']:.1f}s, {row['llm_calls']} model calls, {row['tokens_in'] + row['tokens_out']:,} tokens, "
          f"{row['tool_calls']} tool calls. Timeline: {write_report(path)}")
    return 0 if row["ok"] else 1


def print_row(row: dict) -> None:
    print(f"{'pass' if row['ok'] else 'FAIL':<5}{row['topology']:<10}{row['task']:<16}{row['seconds']:7.1f}s "
          f"{row['tokens_in'] + row['tokens_out']:>7,} tokens  {'; '.join(row['problems'])[:90]}", flush=True)


def print_table(rows: list[dict]) -> None:
    print(f"\n{'topology':<10}{'passed':>9}{'95% range':>14}{'tokens/task':>13}{'median time':>13}")
    for s in summarise(rows):
        print(f"{s.topology:<10}{f'{s.passed}/{s.total}':>9}{f'{s.low:.0%} to {s.high:.0%}':>14}"
              f"{s.tokens:>13,.0f}{s.seconds:>12.1f}s")
    print(f"\n{advice(rows)}")


async def cmd_bench(args, settings: Settings) -> int:
    suite = load_suite(args.agent)
    out = args.out or settings.home / "bench" / suite.root.name
    if args.task:
        suite.tasks = pick(suite, args.task)
    names = args.topologies.split(",")
    if unknown := set(names) - set(TOPOLOGIES):
        raise ValueError(f"unknown topology: {', '.join(unknown)}. Choose from {', '.join(TOPOLOGIES)}")
    live = ChatClient(settings)
    llm = Cassette(args.record, live) if args.record else live
    try:
        rows = await bench(suite, names, args.repeats, settings, llm, out, print_row)
    except ModelUnavailable as e:
        raise ModelUnavailable(f"stopped, because {e}\nFinished runs are saved. "
                               "Run the same command again later and it continues.") from e
    finally:
        await live.aclose()
    print_table(rows)
    print(f"Report: {write_report(out)}")
    return 0


async def cmd_probe(args, settings: Settings) -> int:
    suite = load_suite(args.agent)
    out = args.out or settings.home / "bench" / suite.root.name
    live = ChatClient(settings)

    def show(row):
        print(f"{row['task']:<16}" + (row.get("skipped") or (
            f"right answer {'accepted' if row['accepted_right'] else 'REJECTED'}, "
            f"wrong answer {'caught' if row['caught_wrong'] else 'MISSED'}")), flush=True)
    try:
        rows = await probe(suite, settings, live, out, show)
    finally:
        await live.aclose()
    used = [r for r in rows if "skipped" not in r]
    print(f"\nCaught {sum(r['caught_wrong'] for r in used)}/{len(used)} wrong answers. "
          f"Accepted {sum(r['accepted_right'] for r in used)}/{len(used)} right ones.")
    if (out / "results.jsonl").exists():
        print(f"Added to the report: {write_report(out)}")
    return 0


async def cmd_demo(args, settings: Settings) -> int:
    print("Replaying a recorded run of a real model. No key or network is needed.\n")
    suite = load_suite(STARTER)
    out = settings.home / "demo"
    settings = Settings(model="qwen3.5-2b (recorded)")  # your own settings would not match the recording
    (out / "results.jsonl").unlink(missing_ok=True)
    tape = Cassette(DEMO, speed=args.speed)
    suite.tasks = pick(suite, args.task)
    rows = await bench(suite, list(TOPOLOGIES), 1, settings, tape, out, print_row)
    print_table(rows)
    page = write_report(out)
    print(f"Times above are {args.speed:g}x faster than the recording. Report: {page}")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 0


async def cmd_report(args, settings: Settings) -> int:
    page = write_report(args.source)
    print(page)
    if args.open:
        webbrowser.open(page.resolve().as_uri())
    return 0


async def cmd_ingest(args, settings: Settings) -> int:
    if not args.path.exists():
        raise FileNotFoundError(f"no such file or folder: {args.path}")
    llm = ChatClient(settings)
    store = Store(settings.home / "store.db", embedder(settings, llm))
    try:
        files, chunks = await store.ingest(args.path)
    finally:
        store.close()
        await llm.aclose()
    print(f"Indexed {files} files as {chunks} passages.")
    return 0 if files else 1


async def cmd_doctor(args, settings: Settings) -> int:
    """Check each thing a run depends on, and say what to do about the first that fails."""
    suite = load_suite(args.agent)
    settings = suite.settings(settings)
    print(f"agent      {suite.root.name}: {len(suite.tasks)} tasks\nendpoint   {settings.base_url}\n"
          f"model      {settings.model}" + "".join(f"\n  {r:<9}{m}" for r, m in settings.role_models.items()))
    llm, trace = ChatClient(settings, retries=0), Trace()
    try:
        async with suite.fresh_files() as workspace:
            free = [t.id for t in suite.tasks if not await suite.grade(t, "", workspace, [])]
            print(f"checks     {len(suite.tasks) - len(free)} of {len(suite.tasks)} fail before any work is done, "
                  "as they should")
            if free:
                print(f"           WARNING: an agent that does nothing would pass {', '.join(free)}")
            async with open_kit(settings, llm, workspace, trace, suite=suite) as kit:
                print(f"tools      ok: {', '.join(kit.tools.names())}")
                messages = [{"role": "system", "content": "Use a tool to start on this task."},
                            {"role": "user", "content": suite.tasks[0].prompt}]
                reply = await llm.chat(messages, model=settings.model, tools=kit.tools.specs())
                print(f"model      ok: replied in {reply.seconds:.1f}s")
                if not reply.tool_calls:
                    print("tool use   FAILED: the model answered without calling a tool. Try a different model.")
                    return 1
                print(f"tool use   ok: it called {reply.tool_calls[0].name}")
    except LLMError as e:
        print(f"model      FAILED: {e}\nSet GEMINI_API_KEY, OPENAI_API_KEY, or LLM_BASE_URL and LLM_MODEL. "
              "See .env.example.")
        return 1
    finally:
        await llm.aclose()
    return 0


async def cmd_serve(args, settings: Settings) -> int:
    try:
        import uvicorn

        from .a2a_server import build_app
    except ImportError:
        print('The A2A server needs an extra: pip install -e ".[a2a]"', file=sys.stderr)
        return 1
    url = args.url or f"http://{args.host}:{args.port}/"
    app = build_app(settings, ChatClient(settings), args.workspace, args.topology, url)
    print(f"A2A agent card: {url.rstrip('/')}/.well-known/agent-card.json")
    await uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")).serve()
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="foundry", description=__import__("agentfoundry").__doc__)
    top.add_argument("--version", action="version", version=__version__)
    sub = top.add_subparsers(dest="command", required=True)

    def command(name, fn, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(fn=fn)
        return p

    p = command("demo", cmd_demo, "replay a recorded comparison; needs no key")
    p.add_argument("--speed", type=float, default=20, help="how many times faster than recorded")
    p.add_argument("--task", default="june-best,incident-lead,on-call-file")
    p.add_argument("--no-open", action="store_true", help="do not open the report in a browser")
    folder = {"nargs": "?", "type": Path, "default": STARTER,
              "help": "folder that describes your agent (default: the 12 starter tasks)"}
    p = command("doctor", cmd_doctor, "check an agent folder, its tools and the model before you start")
    p.add_argument("agent", **folder)
    p = command("try", cmd_try, "watch one task on one topology, step by step")
    p.add_argument("agent", **folder)
    p.add_argument("--task", help="which task (default: the first)")
    p.add_argument("-t", "--topology", choices=list(TOPOLOGIES), default="single")
    for name, fn, text in (("bench", cmd_bench, "run every task through every topology and compare them"),
                           ("probe", cmd_probe, "measure whether the verifier catches wrong answers")):
        p = command(name, fn, text)
        p.add_argument("agent", **folder)
        p.add_argument("-o", "--out", type=Path, help="where to keep results (default: .foundry/bench/<agent>)")
        if name == "bench":
            p.add_argument("-t", "--topologies", default=",".join(TOPOLOGIES))
            p.add_argument("-n", "--repeats", type=int, default=1)
            p.add_argument("--task", help="only these task ids, separated by commas")
            p.add_argument("--record", type=Path, help="save every model reply to this file")
    p = command("report", cmd_report, "build the HTML page for a bench folder or one trace file")
    p.add_argument("source", type=Path)
    p.add_argument("--open", action="store_true")
    p = command("ingest", cmd_ingest, "add documents that `foundry serve` can search")
    p.add_argument("path", type=Path)
    p = command("serve", cmd_serve, "offer this workspace to other agents over the A2A protocol")
    p.add_argument("-t", "--topology", choices=list(TOPOLOGIES), default="checked")
    p.add_argument("-w", "--workspace", type=Path, default=Path("."))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9999)
    p.add_argument("--url", help="public address to put on the agent card")
    return top


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args()
    try:
        sys.exit(asyncio.run(args.fn(args, Settings.load())))
    except (ValueError, FileNotFoundError, LLMError, ToolError) as e:
        sys.exit(f"foundry: {e}")
    except KeyboardInterrupt:
        sys.exit(130)
