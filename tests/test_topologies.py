import asyncio

import pytest
from conftest import NO, OK, FakeLLM, plan, say, use

from agentfoundry.llm import LLMError
from agentfoundry.topologies import TOPOLOGIES, run


def go(topology, kit, request="do it"):
    return asyncio.run(asyncio.wait_for(run(topology, request, kit), 10))


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_every_topology_answers(topology, kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "find a", [])), worker=lambda m: say("alpha is 1"))
    outcome = go(topology, kit(llm))
    assert outcome.answer == "alpha is 1" and outcome.complete


@pytest.mark.parametrize("topology", ["checked", "pipeline", "a2a"])
def test_verifier_sees_task_and_evidence_and_rejection_is_acted_on(topology, kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "find a", [])), verifier=[say(NO), say(OK)],
                  worker=[use("lookup", key="a"), say("alpha is 7"), say("alpha is 1")])
    k = kit(llm)
    outcome = go(topology, k, "find a")
    assert outcome.answer == "alpha is 1" and outcome.complete
    first = llm.prompts("verifier")[0]
    assert "find a" in first and "alpha is 1" in first and "alpha is 7" in first
    assert "value 7 is not in the evidence" in llm.prompts("worker")[-1]
    assert k.trace.summary()["rejections"] == 1


@pytest.mark.parametrize("topology", ["checked", "pipeline", "a2a"])
def test_never_approved_work_is_marked_incomplete(topology, kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "x", [])), worker=lambda m: say("alpha is 7"),
                  verifier=lambda m: say(NO))
    outcome = go(topology, kit(llm))
    assert outcome.answer == "alpha is 7" and not outcome.complete


def test_answer_from_a_worker_that_ran_out_of_steps_is_marked_incomplete(kit):
    def worker(messages):
        return say("partial") if "no tool calls left" in messages[-1]["content"] else use("lookup", key="a")
    outcome = go("single", kit(FakeLLM(worker=worker), max_steps=2))
    assert outcome.answer == "partial" and not outcome.complete


def test_unreadable_verdict_is_not_approval(kit):
    llm = FakeLLM(worker=lambda m: say("alpha is 1"), verifier=lambda m: say("looks good to me!"))
    assert not go("checked", kit(llm)).complete


def test_a2a_sends_rejected_work_back_to_the_same_worker_without_the_planner(kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "x", [])), worker=lambda m: say("alpha is 1"),
                  verifier=[say(NO), say(OK)])
    k = kit(llm)
    go("a2a", k)
    assert [(m["agent"], m["to"], m["type"]) for m in k.trace.of("message")] == [
        ("planner", "worker-1", "task"), ("worker-1", "verifier", "result"),
        ("verifier", "worker-1", "revise"), ("worker-1", "verifier", "result"),
        ("verifier", "planner", "verified")]


def overlap(topology, kit):
    running = peak = 0

    async def slow(messages):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return say("done")
    llm = FakeLLM(planner=lambda m: plan(*((str(i), f"part {i}", []) for i in range(3))), worker=slow,
                  writer=lambda m: say("all"))
    assert go(topology, kit(llm)).complete
    return peak


def test_a2a_runs_independent_subtasks_together_and_pipeline_does_not(kit):
    assert overlap("a2a", kit) == 3
    assert overlap("pipeline", kit) == 1


@pytest.mark.parametrize("topology", ["pipeline", "a2a"])
def test_dependent_subtask_waits_and_receives_the_earlier_result(topology, kit):
    llm = FakeLLM(planner=lambda m: plan(("2", "use it", ["1"]), ("1", "find a", [])),
                  worker=lambda m: say("used" if "use it" in m[1]["content"] else "alpha is 1"),
                  writer=lambda m: say("final"))
    assert go(topology, kit(llm)).answer == "final"
    first, second = llm.prompts("worker")
    assert first == "find a" and "alpha is 1" in second
    assert "earlier_subtask(find a) returned:\nalpha is 1" in llm.prompts("verifier")[1]


@pytest.mark.parametrize("bad", [
    say("no json here"), say({"subtasks": []}), plan(("1", "x", ["9"])), plan(("1", "x", ["2"]), ("2", "y", ["1"])),
    plan(("1", "x", []), ("1", "y", [])), plan(*((str(i), "x", []) for i in range(20)))])
def test_unusable_plan_falls_back_to_one_subtask_and_says_why(bad, kit):
    llm = FakeLLM(planner=lambda m: bad, worker=lambda m: say("answer"))
    k = kit(llm)
    assert go("pipeline", k, "the request").answer == "answer"
    assert llm.prompts("worker") == ["the request"]
    assert k.trace.of("plan")[0]["problem"]


def test_a_one_step_plan_keeps_the_users_own_words(kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "make the file", [])), worker=lambda m: say("done"))
    k = kit(llm)
    go("pipeline", k, "make the file and list every team in it")
    assert llm.prompts("worker") == ["make the file and list every team in it"]
    assert not k.trace.of("plan")[0]["problem"]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_model_failure_is_reported_not_passed_off_as_an_answer(topology, kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "x", [])), worker=lambda m: LLMError("HTTP 401"))
    outcome = go(topology, kit(llm))
    assert outcome.answer == "" and outcome.error == "HTTP 401" and not outcome.complete


def test_a_bug_in_a_peer_surfaces_instead_of_hanging(kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "x", [])), worker=lambda m: KeyError("bug"))
    with pytest.raises(ExceptionGroup):
        go("a2a", kit(llm))


def test_deadline_is_reported(kit):
    async def forever(messages):
        await asyncio.sleep(60)
    llm = FakeLLM(planner=lambda m: plan(("1", "x", [])), worker=forever)
    assert "deadline" in go("a2a", kit(llm, deadline=0.1)).error


def test_each_role_can_use_its_own_model(kit):
    llm = FakeLLM(planner=lambda m: plan(("1", "x", [])), worker=lambda m: say("a"))
    go("pipeline", kit(llm, model="big", role_models={"verifier": "small"}))
    assert {(r, m) for r, m, _ in llm.calls} == {("planner", "big"), ("worker", "big"), ("verifier", "small")}
