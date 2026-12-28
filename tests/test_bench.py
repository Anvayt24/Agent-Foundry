import asyncio
import json
import re
from pathlib import Path

import pytest
from conftest import NO, FakeLLM, plan, say, use

from agentfoundry import topologies
from agentfoundry.bench import advice, bench, corrupt, mcnemar, probe, summarise, wilson
from agentfoundry.config import Settings
from agentfoundry.llm import ModelUnavailable
from agentfoundry.report import write_report
from agentfoundry.suite import STARTER, Task, load_suite, mentions


@pytest.mark.parametrize("text,value,found", [
    ("port 8443.", "8443", True), ("port **8443**", "8443", True), ("port 18443", "8443", False),
    ("1,235 units", "1235", True), ("$21.75/kg", "21.75", True), ("121.75", "21.75", False),
    ("21.755", "21.75", False), ("45.5 days", "45", False), ("EAST region", "east", True),
    ("northeast", "east", False)])
def test_mentions_matches_whole_values(text, value, found):
    assert mentions(text, value) is found


def test_grading_checks_answer_and_files(tmp_path):
    task = Task("t", "write", "p", contains=["yes"], excludes=["no"], file="o.txt", file_contains=["a"],
                file_excludes=["b"])
    assert task.problems("yes", tmp_path) == ["o.txt was not created"]
    (tmp_path / "o.txt").write_text("a", encoding="utf-8")
    assert task.problems("yes", tmp_path) == []
    (tmp_path / "o.txt").write_text("a b", encoding="utf-8")
    assert task.problems("yes", tmp_path) == ["o.txt should not have 'b'"]
    (tmp_path / "o.txt").write_text("a", encoding="utf-8")
    assert task.problems("no", tmp_path) == ["missing 'yes'", "should not say 'no'"]


@pytest.mark.parametrize("body,message", [
    ('[[task]]\nid="a"\nkind="k"\nprompt="p"', "nothing to grade"), ("", "no .*task"),
    ('[[task]]\nid="a"\nkind="k"\nprompt="p"\ncontian=["x"]', "contian")])
def test_a_broken_suite_is_explained(body, message, tmp_path):
    (tmp_path / "tasks.toml").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_suite(tmp_path)


def test_every_starter_answer_is_really_in_the_starter_files():
    suite = load_suite(STARTER)
    text = "\n".join(f"{p.stem} {p.read_text(encoding='utf-8')}" for d in (suite.files, suite.knowledge)
                     for p in d.rglob("*") if p.is_file())
    for task in suite.tasks:
        if task.kind != "sum":
            assert all(mentions(text, v) for v in task.contains + task.file_contains), task.id
    assert "reykjavik" not in text.lower()


def test_statistics():
    low, high = wilson(8, 10)
    assert (round(low, 2), round(high, 2)) == (0.49, 0.94)
    assert wilson(0, 10)[0] == 0 and wilson(10, 10)[1] == 1
    a, b = {(i, 0): True for i in range(6)}, {(i, 0): False for i in range(6)}
    assert mcnemar(a, b) == pytest.approx(0.03125) and mcnemar(a, a) == 1


def rows(**passes):
    cost = {"single": 100, "a2a": 400}
    return [{"topology": t, "task": str(i), "repeat": 0, "ok": bool(ok), "tokens_in": cost[t], "tokens_out": 0,
             "seconds": 1, "llm_calls": 1} for t, oks in passes.items() for i, ok in enumerate(oks)]


def test_advice_does_not_overclaim():
    noisy = advice(rows(single=[1] * 8 + [0] * 2, a2a=[1] * 9 + [0]))
    assert noisy.startswith("Use single") and "could be chance" in noisy and "4.0x" in noisy
    clear = advice(rows(single=[0] * 10, a2a=[1] * 10))
    assert clear.startswith("Use a2a") and "chance" not in clear
    assert advice(rows(single=[0] * 5, a2a=[1] * 5)).startswith("Too few runs")
    assert advice(rows(single=[0] * 9, a2a=[0] * 9)).startswith("Nothing passed")
    poor = advice(rows(single=[1] * 4 + [0] * 6, a2a=[1] * 5 + [0] * 5))
    assert poor.startswith("No topology did more than half") and "choose now: use single" in poor


def worker(messages):
    """Answers the billing-port task by really calling the tools."""
    if messages[-1]["role"] != "tool":
        return use("text_search", text="port", pattern="billing.toml")
    return say("The port is " + re.search(r"\d{4}", messages[-1]["content"])[0])


def tiny_suite():
    suite = load_suite(STARTER)
    suite.tasks = [t for t in suite.tasks if t.id == "billing-port"]
    return suite


def test_bench_end_to_end_resumes_and_reports(tmp_path):
    llm = FakeLLM(planner=lambda m: plan(("1", "find </script> it", [])), worker=worker)
    out = asyncio.run(bench(tiny_suite(), ["single", "a2a"], 1, Settings(), llm, tmp_path))
    assert [(r["topology"], r["ok"], r["tool_calls"]) for r in out] == [("single", True, 1), ("a2a", True, 1)]
    used = len(llm.calls)
    again = asyncio.run(bench(tiny_suite(), ["single", "a2a"], 1, Settings(), llm, tmp_path))
    assert again == out and len(llm.calls) == used
    assert summarise(out)[0].passed == 1
    html = write_report(tmp_path).read_text(encoding="utf-8")
    data = html.split('id="data">')[1].split("</script>")[0]
    assert len(json.loads(data)["traces"]) == 2


def test_a_run_the_model_could_not_serve_is_not_counted_as_a_failure(tmp_path):
    answers = [ModelUnavailable("quota is used up")]
    llm = FakeLLM(worker=lambda m: answers.pop() if answers and len(llm.calls) > 2 else worker(m))
    with pytest.raises(ModelUnavailable):  # the second run is cut off
        asyncio.run(bench(tiny_suite(), ["single"], 3, Settings(), llm, tmp_path))
    out = asyncio.run(bench(tiny_suite(), ["single"], 3, Settings(), llm, tmp_path))
    assert [(r["repeat"], r["ok"]) for r in out] == [(0, True), (1, True), (2, True)]


def test_the_readme_example_of_a_new_architecture_can_be_compared(tmp_path, monkeypatch):
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(async def planned.*?)```", readme, re.S)[1]
    scope = dict(vars(topologies))
    exec(code, scope)
    monkeypatch.setitem(topologies.TOPOLOGIES, "planned", scope["planned"])
    llm = FakeLLM(planner=lambda m: plan(("1", "find the port", [])), worker=worker, verifier=lambda m: say(NO))
    out = asyncio.run(bench(tiny_suite(), ["planned", "pipeline"], 1, Settings(), llm, tmp_path))
    # Both plan. Only the pipeline asks the verifier, which rejects twice here.
    assert [(r["topology"], r["ok"], r["llm_calls"]) for r in out] == [("planned", True, 3), ("pipeline", True, 7)]
    assert "planned" in write_report(tmp_path).read_text(encoding="utf-8")


@pytest.mark.parametrize("answer,contains", [("port 8443", ["8443"]), ("it is Priya Raman", ["Priya Raman"]),
                                             ("0", ["0"]), ("9", ["9"])])
def test_corrupt_makes_a_right_answer_wrong(answer, contains, tmp_path):
    task = Task("t", "k", "p", contains=contains)
    assert task.problems(answer, tmp_path) == [] and task.problems(corrupt(answer, task), tmp_path)


def test_probe_tells_a_real_verifier_from_a_rubber_stamp(tmp_path):
    def strict(messages):
        evidence, answer = messages[1]["content"].split("ANSWER TO CHECK")
        port = re.search(r"\d{4}", answer)[0]
        return say({"reason": "r", "ok": port in evidence})
    for verifier, caught in ((strict, True), (lambda m: say({"reason": "r", "ok": True}), False)):
        row = asyncio.run(probe(tiny_suite(), Settings(), FakeLLM(worker=worker, verifier=verifier), tmp_path))[0]
        assert row["accepted_right"] and row["caught_wrong"] is caught
