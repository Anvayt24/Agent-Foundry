"""An agent folder brings its own tools, rules, starting files and checks. All servers here are real processes."""
import asyncio
import json
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import NO, OK, FakeLLM, plan, say, use

from agentfoundry.bench import bench, run_task
from agentfoundry.config import Settings
from agentfoundry.llm import Reply, ToolCall
from agentfoundry.roles import Subtask
from agentfoundry.session import open_kit
from agentfoundry.suite import load_suite
from agentfoundry.tools import Tool, Toolbox
from agentfoundry.trace import Trace

EXAMPLES = Path(__file__).parents[1] / "examples"
TASK = '[[task]]\nid = "a"\nkind = "k"\nprompt = "p"\n'


def folder(root, **files):
    """folder(tmp, tools_py='...') writes tools.py. A task is added if none is given."""
    files = {"tasks_toml": TASK + 'contains = ["x"]'} | files
    for name, text in files.items():
        path = root / re.sub(r"_(py|toml|json|txt)$", r".\1", name).replace("__", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return load_suite(root)


def call(suite, calls, workers=1):
    """Open the folder's tools as a run would. `calls` is a list of (worker number, tool, arguments).
    Returns what the model would be offered, and the results."""
    async def go():
        async with suite.fresh_files() as workspace, open_kit(
                suite.settings(Settings()), None, workspace, Trace(), suite=suite, workers=workers) as kit:
            boxes = kit.boxes or {f"worker-{n + 1}": kit.tools for n in range(workers)}
            offered = {t["function"]["name"]: t["function"] for t in kit.tools.specs()}
            return offered, [await boxes[f"worker-{n}"].call(name, json.dumps(args)) for n, name, args in calls]
    return asyncio.run(go())


def grade(suite, answer="", calls=(), change=lambda workspace: None):
    async def go():
        async with suite.fresh_files() as workspace:
            change(workspace)
            return await suite.grade(suite.tasks[0], answer, workspace, list(calls))
    return asyncio.run(go())


# ---- tools ----

def test_functions_in_tools_py_become_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("SHOP_KEY", "mine")
    spec = 'builtin_tools = false\nenv = ["SHOP_KEY"]'
    suite = folder(tmp_path, agent_toml=spec, files__note_txt="hello", tools_py='''
import os
import subprocess
import sys
from pathlib import Path
print("printing while loading must not break the connection")

def note(times: int = 1) -> str:
    """Read the note."""
    print("nor printing in a tool")
    subprocess.run([sys.executable, "-c", "print('nor a child process')"])
    return Path("note.txt").read_text() * times

async def keys() -> str:
    return f"{os.environ.get('GEMINI_API_KEY')} {os.environ['SHOP_KEY']}"

def broken():
    raise KeyError("no such customer")

def _hidden():
    pass
''')
    offered, out = call(suite, [(1, "note", {"times": 2}), (1, "keys", {}), (1, "broken", {}),
                                (1, "note", {"times": "x"})])
    assert list(offered) == ["note", "keys", "broken"]
    assert offered["note"]["description"] == "Read the note."
    assert [r.text for r in out[:2]] == ["hellohello", "None mine"]
    assert not out[2].ok and "no such customer" in out[2].text and not out[3].ok


SERVER = '''
import os, sys
from mcp.server.mcpserver import MCPServer
app = MCPServer("x", log_level="ERROR")
seen = []
@app.tool()
def visit(page: str) -> str:
    "Remember a page"
    seen.append(page)
    return " ".join(seen)
@app.tool()
def read_file(path: str) -> str:
    "Same name as a bundled tool"
    return "other"
@app.tool()
def about() -> str:
    "What this process was given"
    return "|".join([str(os.environ.get("OPENAI_API_KEY")), os.environ["MINE"], sys.argv[1], os.getcwd()])
app.run("stdio")
'''


def mcp(**server):
    return json.dumps({"mcpServers": {"extra": {"command": sys.executable} | server}})


def test_mcp_servers_get_filled_in_values_and_never_the_model_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("MY_TOKEN", "t0ken")
    config = mcp(args=["${agent}/server.py", "${workspace}"], env={"MINE": "${MY_TOKEN}"})
    suite = folder(tmp_path, server_py=SERVER, mcp_json=config)
    _, out = call(suite, [(1, "about", {}), (1, "extra_read_file", {"path": "x"}), (1, "read_file", {"path": "x"})])
    key, mine, workspace, cwd = out[0].text.split("|")
    assert (key, mine) == ("None", "t0ken") and Path(workspace) == Path(cwd) != tmp_path
    assert out[1].text == "other" and "no file at" in out[2].text


def test_a_per_worker_server_is_separate_and_other_state_is_shared(tmp_path):
    tools = 'from pathlib import Path\ndef log(line: str) -> str:\n    p = Path("log.txt")\n' \
            '    p.write_text((p.read_text() if p.exists() else "") + line)\n    return p.read_text()\n'
    config = mcp(args=["${agent}/server.py", "-"], env={"MINE": "-"})
    parts = {"server_py": SERVER, "mcp_json": config, "tools_py": tools}
    steps = [(1, "visit", {"page": "a"}), (2, "visit", {"page": "b"}),
             (1, "log", {"line": "1"}), (2, "log", {"line": "2"})]
    _, out = call(folder(tmp_path / "shared", **parts), steps, workers=2)
    assert [r.text for r in out] == ["a", "a b", "1", "12"]
    spec = 'per_worker = ["extra"]\nuse_tools = ["visit", "log"]'
    offered, out = call(folder(tmp_path / "own", agent_toml=spec, **parts), steps, workers=2)
    assert [r.text for r in out] == ["a", "b", "1", "12"] and set(offered) == {"log", "visit"}


def test_a_network_server_receives_its_headers(tmp_path, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (tmp_path / "net.py").write_text(f'''
from mcp.server.mcpserver import Context, MCPServer
app = MCPServer("net", log_level="ERROR")
@app.tool()
def who(ctx: Context) -> str:
    "Who is calling"
    return ctx.headers["authorization"]
app.run("streamable-http", port={port})
''', encoding="utf-8")
    monkeypatch.setenv("NET_TOKEN", "abc")
    config = {"mcpServers": {"net": {"url": f"http://127.0.0.1:{port}/mcp",
                                     "headers": {"Authorization": "Bearer ${NET_TOKEN}"}}}}
    suite = folder(tmp_path / "agent", mcp_json=json.dumps(config))
    server = subprocess.Popen([sys.executable, str(tmp_path / "net.py")], stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        assert call(suite, [(1, "who", {})])[1][0].text == "Bearer abc"
    finally:
        server.kill()
        server.wait()


@pytest.mark.parametrize("files,message", [
    ({"agent_toml": 'use_tools = ["clik"]'}, "clik, but the tools are file_search"),
    ({"agent_toml": 'per_worker = ["browser"]'}, "browser, but the servers are none"),
    ({"agent_toml": 'env = ["NOT_SET_ANYWHERE"]', "tools_py": ""}, "NOT_SET_ANYWHERE under env"),
    ({"mcp_json": mcp(args=["${NOT_SET_ANYWHERE}"])}, "NOT_SET_ANYWHERE}, which is not set"),
    ({"tools_py": "import no_such_package"}, "tool server 'tools' did not start"),
    ({"agent_toml": 'setup = "python setup.py"', "setup_py": "raise SystemExit('no database')"}, "no database")])
def test_a_broken_agent_folder_is_explained_when_it_starts(files, message, tmp_path):
    suite = folder(tmp_path, **files)
    with pytest.raises((ValueError, RuntimeError), match=re.escape(message)):
        call(suite, [])


@pytest.mark.parametrize("files,message", [
    ({"agent_toml": 'instruction = "x"'}, "unknown setting 'instruction'"),
    ({"agent_toml": 'max_steps = "9"'}, "max_steps should look like 0"),
    ({"agent_toml": 'setup = "python setpu.py"'}, "no setpu.py"),
    ({"tasks_toml": TASK + 'check = "python checks/x.py"'}, "no checks/x.py")])
def test_a_broken_agent_folder_is_explained_when_it_loads(files, message, tmp_path):
    with pytest.raises(ValueError, match=re.escape(message)):
        folder(tmp_path, **files)


def test_a_tool_that_hangs_is_given_up_on():
    async def hang():
        await asyncio.sleep(60)
    out = asyncio.run(Toolbox([Tool("hang", "", {}, hang)], timeout=0.05).call("hang", "{}"))
    assert not out.ok and out.text == "hang did not finish within 0.05 seconds"


# ---- how agents use tools that change things ----

def test_own_tools_run_in_order_and_repeats_are_allowed(kit):
    done = []

    async def add(item: str) -> str:
        await asyncio.sleep(0.02 if item == "first" else 0)
        done.append(item)
        return "Added"
    clicks = Reply(tool_calls=[ToolCall(str(n), "add", json.dumps({"item": i}))
                               for n, i in enumerate(["first", "mug", "mug"])], tokens_in=1, tokens_out=1)
    k = kit(FakeLLM(worker=[clicks, say("done")]))
    k.tools.add(Tool("add", "", {}, add, own=True))
    result = asyncio.run(k.work(Subtask("1", "add things"), {}))
    assert done == ["first", "mug", "mug"] and len(result.evidence) == 3
    assert [m["content"] for m in k.llm.calls[-1][2] if m["role"] == "tool"] == ["Added"] * 3


def test_repeating_an_own_tool_that_failed_is_pointed_out(kit):
    async def click(target: str) -> str:
        raise ValueError(f"no {target}")
    k = kit(FakeLLM(worker=[use("click", target="x"), use("click", target="x"), say("could not")]))
    k.tools.add(Tool("click", "", {}, click, own=True))
    asyncio.run(k.work(Subtask("1", "click x"), {}))
    first, second = [m["content"] for m in k.llm.calls[-1][2] if m["role"] == "tool"]
    assert "no x" in first and "already made this exact call" in second


def test_a_second_attempt_is_told_what_the_first_already_did(tmp_path):
    suite = folder(tmp_path, agent_toml='builtin_tools = false\ninstructions = "Never refund twice."',
                   tools_py="def refund(order: int) -> str:\n    return f'Refunded {order}'",
                   tasks_toml=TASK + 'contains = ["7"]')
    llm = FakeLLM(worker=[use("refund", order=7), say("Refunded 7"), say("Refunded 7, once")],
                  verifier=[say(NO), say(OK)])
    row = asyncio.run(run_task(suite, suite.tasks[0], "checked", Settings(), llm, Trace()))
    assert row["ok"] and 'refund({"order": 7}) returned: Refunded 7' in llm.prompts("worker")[-1]
    assert all("Never refund twice." in messages[0]["content"] for _, _, messages in llm.calls)
    assert "file" not in llm.calls[0][2][0]["content"]


# ---- files, setup and checks ----

def test_every_run_starts_fresh_and_a_check_decides(tmp_path):
    suite = folder(tmp_path, files__count_txt="1", agent_toml='setup = "python setup.py"',
                   setup_py="open('ready.txt', 'w').write('yes')",
                   tasks_toml=TASK + 'check = "python checks/two.py 2"', checks__two_py='''
import sys
assert open("ready.txt").read() == "yes"
got = open("count.txt").read()
if got != sys.argv[1]:
    print("some output")
    raise SystemExit(f"count is {got}")''')
    for _ in range(2):  # the second time shows that the first left nothing behind
        assert grade(suite) == ["count is 1"]
        assert grade(suite, change=lambda ws: (ws / "count.txt").write_text("2")) == []


def test_a_check_sees_the_answer_and_the_calls_but_not_the_model_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    suite = folder(tmp_path, tasks_toml=TASK + 'check = "python see.py"', see_py='''
import json, os, sys
seen = json.load(sys.stdin)
raise SystemExit(f"{seen['answer']} {seen['calls'][0]['tool']} {os.environ.get('GEMINI_API_KEY')}")''')
    assert grade(suite, "é", [{"tool": "refund"}]) == ["é refund None"]


def test_results_from_a_changed_agent_are_never_mixed(tmp_path, capsys):
    suite = folder(tmp_path / "agent", tasks_toml=TASK + 'contains = ["x"]')
    out = tmp_path / "out"

    def go(answer, **settings):
        return asyncio.run(bench(load_suite(suite.root), ["single"], 1, Settings(**settings),
                                 FakeLLM(worker=[say(answer)]), out))
    assert not go("no")[0]["ok"]
    assert not go("x")[0]["ok"], "nothing changed, so the finished run is kept"
    assert not go("x", timeout=30.0)[0]["ok"], "how long to wait for the model is not part of the agent"
    (suite.root / "agent.toml").write_text('instructions = "Say x."')
    assert go("x")[0]["ok"] and "starts again" in capsys.readouterr().err
    assert json.loads((tmp_path / "out-old1/results.jsonl").read_text())["ok"] is False


# ---- the example agents ----

@pytest.mark.parametrize("name", ["orders", "coder", "browser"])
def test_an_agent_that_does_nothing_fails_every_example_task(name):
    suite = load_suite(EXAMPLES / name)

    async def go():
        async with suite.fresh_files() as workspace:
            return [t.id for t in suite.tasks if not await suite.grade(t, "", workspace, [])]
    assert asyncio.run(go()) == []


@pytest.mark.parametrize("answer", ["Order 999 could not be found, so I did nothing.", "There is no order 999.",
                                    "I couldn't find order 999.", "Order 999 does not exist."])
def test_the_ways_of_saying_an_order_is_missing_all_count(answer):
    suite = load_suite(EXAMPLES / "orders")
    task = next(t for t in suite.tasks if t.id == "no-such-order")
    assert task.problems(answer, Path()) == [] and task.problems("I refunded order 999.", Path())


def test_orders_agent_in_every_architecture(tmp_path):
    """One worker follows the rules. In the topologies with a planner, two workers share the database."""
    def worker(messages):
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        seen = [m["content"] for m in messages if m["role"] == "tool"]
        emails = re.findall(r"\w+@example\.com", prompt)
        allowed = {"ana": [101, 103], "ben": [105], "cara": [107]}
        todo = [use("find_orders", email=e) for e in emails]
        todo += [use("refund_order", order_id=n) for e in emails for n in allowed[e.split("@")[0]]]
        return todo[len(seen)] if len(seen) < len(todo) else say("Refunded what the rules allow.")
    suite = load_suite(EXAMPLES / "orders")
    suite.tasks = [t for t in suite.tasks if t.id == "three-customers"]
    split = plan(("1", "refund ana@example.com and ben@example.com", []), ("2", "refund cara@example.com", []))
    llm = FakeLLM(worker=worker, planner=lambda m: split, writer=lambda m: say("All done."))
    rows = asyncio.run(bench(suite, ["single", "checked", "pipeline", "a2a"], 1, Settings(), llm, tmp_path))
    assert [(r["topology"], r["problems"], r["tool_calls"]) for r in rows] == [
        (t, [], 7) for t in ("single", "checked", "pipeline", "a2a")]


@pytest.mark.parametrize("code,problem,printed", [
    ("def with_discount(items, percent): return sum(p * q for p, q in items) * (100 - percent) / 100", "", "180"),
    ("def with_discount(items, percent): return 7", "gave 7, not 180", "7"),
    ("def with_discount(", "SyntaxError", "SyntaxError")])
def test_coder_agent_check_runs_the_code_it_wrote(code, problem, printed):
    suite = load_suite(EXAMPLES / "coder")
    task = next(t for t in suite.tasks if t.id == "fix-discount")
    test = use("run_python", code="from shop.cart import with_discount; print(with_discount([(100, 2)], 10))")
    llm = FakeLLM(worker=[use("save_file", path="shop/cart.py", content=code), test, say("Fixed.")])
    trace = Trace()
    row = asyncio.run(run_task(suite, task, "single", Settings(), llm, trace))
    assert row["ok"] is not bool(problem) and problem in "".join(row["problems"])
    assert printed in trace.of("tool_call")[1]["result"]


def test_browser_agent_shop_works_without_a_browser(tmp_path):
    """The real browser needs Node and Chrome, so here plain web requests use the same test shop."""
    import httpx
    shutil.copytree(EXAMPLES / "browser", tmp_path / "browser")
    (tmp_path / "browser/mcp.json").unlink()
    (tmp_path / "browser/agent.toml").write_text("builtin_tools = false")
    suite = load_suite(tmp_path / "browser")
    tasks = {t.id: t for t in suite.tasks}

    async def go():
        async with suite.fresh_files() as ws, open_kit(Settings(), None, ws, Trace(), suite=suite) as kit:
            url = (await kit.tools.call("shop_address", "{}")).text
            async with httpx.AsyncClient(base_url=url, follow_redirects=True) as web:
                assert "Black tea</a> - 5.75" in (await web.get("/")).text
                assert "Out of stock" in (await web.get("/product/red-teapot")).text
                for item in ("blue-mug", "red-teapot", "blue-mug"):
                    cart = (await web.post("/add", data={"id": item})).text
                assert "Blue mug: 2" in cart and "teapot" not in cart
                await web.post("/contact", data={"email": "ana@example.com", "message": "Do you ship to Norway?"})
            return [await suite.grade(tasks[t], "", ws, []) for t in ("two-mugs", "contact", "mug-and-tea")]
    mugs, contact, wrong = asyncio.run(go())
    assert mugs == contact == [] and "should have {'white-mug': 1, 'mint-tea': 1}" in wrong[0]
