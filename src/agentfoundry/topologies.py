"""Four ways to arrange the same agents. This file is the thing the workbench compares.

  single    one worker, no plan, no check
  checked   one worker, and a verifier that can send the work back
  pipeline  plan, then work and verify each subtask in order, run by a central loop
  a2a       the same roles as peers with inboxes; independent subtasks run at the same time
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from .config import Settings
from .llm import LLMError, ModelUnavailable
from .messaging import Kind, Message, MessageBus
from .roles import Kit, Result, Subtask
from .tools import root_cause


@dataclass
class Outcome:
    answer: str
    results: list[Result] = field(default_factory=list)
    error: str = ""
    unavailable: bool = False  # the model could not be used, so this run says nothing about the agents

    @property
    def complete(self) -> bool:
        """False if anything failed or was never approved, so a partial answer is never silent."""
        return not self.error and all(r.status == "done" for r in self.results)


async def single(request: str, kit: Kit) -> Outcome:
    result = await kit.work(Subtask("1", request), {})
    return Outcome(result.text, [result], result.error)


async def _work_and_check(subtask: Subtask, done: dict[str, Result], kit: Kit) -> Result:
    result = await kit.work(subtask, done)
    result.verdict = await kit.verify(result)
    for _ in range(kit.settings.max_revisions):
        if result.verdict.ok:
            break
        result = await kit.work(subtask, done, previous=result)
        result.verdict = await kit.verify(result)
    return result


async def checked(request: str, kit: Kit) -> Outcome:
    result = await _work_and_check(Subtask("1", request), {}, kit)
    return Outcome(result.text, [result], result.error)


async def pipeline(request: str, kit: Kit) -> Outcome:
    done: dict[str, Result] = {}
    for subtask in await kit.plan(request):
        done[subtask.id] = await _work_and_check(subtask, done, kit)
    results = list(done.values())
    return Outcome(await kit.write(request, results), results)


async def a2a(request: str, kit: Kit) -> Outcome:
    bus = MessageBus(kit.trace)
    names = [f"worker-{i + 1}" for i in range(kit.settings.workers)]
    for name in ("planner", "verifier", *names):
        bus.register(name)
    done: dict[str, Result] = {}

    async def worker(name: str) -> None:
        while True:
            msg = await bus.receive(name)
            previous = msg.payload if msg.kind is Kind.REVISE else None
            subtask = previous.subtask if previous else msg.payload
            result = await kit.work(subtask, done, name, previous)
            bus.send(Message(name, "verifier", Kind.RESULT, result, subtask.id, msg.attempt))

    async def verifier() -> None:
        while True:
            msg = await bus.receive("verifier")
            result: Result = msg.payload
            result.verdict = await kit.verify(result)
            if not result.verdict.ok and msg.attempt < kit.settings.max_revisions:
                # Straight back to the peer who did the work. The planner is not involved.
                bus.send(Message("verifier", msg.sender, Kind.REVISE, result, msg.task_id, msg.attempt + 1))
            else:
                bus.send(Message("verifier", "planner", Kind.VERIFIED, result, msg.task_id, msg.attempt))

    async def planner() -> Outcome:
        plan = await kit.plan(request)
        load = dict.fromkeys(names, 0)
        owner: dict[str, str] = {}

        def dispatch() -> None:
            for subtask in plan:
                if subtask.id not in owner and set(subtask.depends_on) <= done.keys():
                    name = min(load, key=load.get)
                    owner[subtask.id], load[name] = name, load[name] + 1
                    bus.send(Message("planner", name, Kind.TASK, subtask, subtask.id))

        dispatch()
        while len(done) < len(plan):
            msg = await bus.receive("planner")
            done[msg.task_id] = msg.payload
            load[owner[msg.task_id]] -= 1
            dispatch()
        results = [done[s.id] for s in plan]
        return Outcome(await kit.write(request, results), results)

    # If any peer crashes, the group cancels the rest and the error reaches run().
    async with asyncio.TaskGroup() as group:
        peers = [group.create_task(worker(n)) for n in names] + [group.create_task(verifier())]
        outcome = await group.create_task(planner())
        for peer in peers:
            peer.cancel()
    return outcome


TOPOLOGIES: dict[str, Callable[[str, Kit], Awaitable[Outcome]]] = {
    "single": single, "checked": checked, "pipeline": pipeline, "a2a": a2a}


ONE_WORKER = {"single", "checked", "pipeline"}


def workers(topology: str, settings: Settings) -> int:
    """How many copies of a per_worker tool to start. A new architecture may use all the workers."""
    return 1 if topology in ONE_WORKER else settings.workers


async def run(topology: str, request: str, kit: Kit) -> Outcome:
    kit.trace.restart_clock()
    try:
        async with asyncio.timeout(kit.settings.deadline):
            outcome = await TOPOLOGIES[topology](request, kit)
    except TimeoutError:
        outcome = Outcome("", error=f"stopped after the {kit.settings.deadline:g}s deadline")
    except (LLMError, ExceptionGroup) as e:
        cause = root_cause(e)
        if not isinstance(cause, LLMError):
            raise
        outcome = Outcome("", error=str(cause), unavailable=isinstance(cause, ModelUnavailable))
    kit.trace.add("run_end", "planner" if topology in ("pipeline", "a2a") else "worker",
                  answer=outcome.answer, complete=outcome.complete, error=outcome.error)
    return outcome
