"""The three roles: planner, worker, verifier. No role knows which topology it is running in."""
from __future__ import annotations

from dataclasses import dataclass, field

from .agent import Agent, AgentResult, Evidence
from .config import Settings
from .llm import LLM
from .tools import Toolbox
from .trace import Trace

WORKER = """You complete one task using tools.
- Facts may be in workspace files or, if you have search_knowledge, in the knowledge base. If one has \
nothing, try the other. To see every file, use file_search with '*'.
- Look things up with tools. Never guess a file's contents, a number or a name.
- If a tool fails, read the error and try another way.
- If the information is not there, say plainly that it was not found.
- Finish with a short, direct answer that states the exact values you found and the file each came from."""

# For an agent without the file tools: nothing about files, and more about acting.
OWN_TOOLS_WORKER = """You complete one task using tools.
- Look things up with tools, but only what this task needs. Never guess a number, a name or a result.
- If the task asks for an action, do it with a tool. Do only what was asked, and do it once.
- If a tool fails, read the error and try another way.
- If the information is not there, or the rules do not allow the action, say so plainly.
- Finish with a short, direct answer that states what you did and the exact values you found."""

PLANNER = """You split a request into subtasks for workers who have tools: {tools}.
- Use as few subtasks as possible. If one worker can do it in a few steps, return exactly one subtask.
- Split only into parts that can be done separately, such as one per file or per item.
- A worker sees only its own subtask and the results of the subtasks it depends on, so write each \
subtask to stand alone, with every name and detail it needs.
- depends_on lists the ids of subtasks whose results are needed first. Leave it empty if there are none.
Reply with JSON: {{"subtasks": [{{"id": "1", "task": "...", "depends_on": []}}]}}"""

VERIFIER = """You check a worker's answer against the evidence, which is what its tools returned.
Reject the answer if any of these is true:
- a value in the answer differs from the evidence, or does not appear in it
- it leaves out part of what the task asked for
- it claims to have saved or changed something, but no tool result shows that
Otherwise accept it. Saying that something was not found is acceptable if the evidence shows a real search.
Do not reject for style or wording.
Reply with JSON: {"reason": "one sentence naming the exact value or gap", "ok": true or false}"""

WRITER = """You write the final answer to a request from finished subtask results.
Use only what the results say. Give the answer first, with the exact values. If a result is marked as \
failed or unverified, say so."""

PLAN_SCHEMA = {"type": "object", "required": ["subtasks"], "properties": {"subtasks": {
    "type": "array", "items": {"type": "object", "required": ["id", "task", "depends_on"], "properties": {
        "id": {"type": "string"}, "task": {"type": "string"},
        "depends_on": {"type": "array", "items": {"type": "string"}}}}}}}
VERDICT_SCHEMA = {"type": "object", "required": ["reason", "ok"], "properties": {
    "reason": {"type": "string"}, "ok": {"type": "boolean"}}}


@dataclass
class Subtask:
    id: str
    task: str
    depends_on: list[str] = field(default_factory=list)


@dataclass
class Verdict:
    ok: bool
    reason: str


@dataclass
class Result:
    subtask: Subtask
    text: str
    evidence: list[Evidence] = field(default_factory=list)
    verdict: Verdict | None = None
    error: str = ""
    out_of_steps: bool = False

    @property
    def status(self) -> str:
        if self.error:
            return "failed"
        if self.verdict:
            return "done" if self.verdict.ok else "unverified"
        return "unfinished" if self.out_of_steps else "done"


@dataclass
class Kit:
    """Everything a run needs. The roles are methods so every topology uses the same ones."""
    settings: Settings
    llm: LLM
    tools: Toolbox
    trace: Trace
    instructions: str = ""  # the rules from agent.toml
    boxes: dict[str, Toolbox] = field(default_factory=dict)  # worker name to tools, if any are not shared
    separate: list[str] = field(default_factory=list)        # which servers those are

    def _agent(self, name: str, role: str, system: str, tools: Toolbox | None = None) -> Agent:
        if self.instructions:
            system += f"\n\nRules for this job:\n{self.instructions.strip()}"
        return Agent(name, system, self.llm, self.settings.model_for(role), self.trace, tools,
                     self.settings.max_steps)

    async def plan(self, request: str) -> list[Subtask]:
        system = PLANNER.format(tools=", ".join(self.tools.names()))
        if self.boxes:
            system += (f"\nEach worker has its own separate {' and '.join(self.separate)}, so keep steps that "
                       "build on each other there in one subtask.")
        agent = self._agent("planner", "planner", system)
        data = await agent.ask_json(request, PLAN_SCHEMA)
        plan, problem = check_plan(data, self.settings.max_subtasks)
        if problem or len(plan) == 1:
            # One subtask is the whole request. Use the user's words: a paraphrase loses details.
            plan = [Subtask("1", request)]
        self.trace.add("plan", "planner", subtasks=[vars(s) for s in plan], problem=problem)
        return plan

    async def work(self, subtask: Subtask, done: dict[str, Result], name: str = "worker",
                   previous: Result | None = None) -> Result:
        prompt = subtask.task
        earlier = [done[dep] for dep in subtask.depends_on]
        for r in earlier:
            prompt += f"\n\nResult of an earlier subtask ({r.subtask.task}):\n{r.text}"
        if previous and previous.verdict:
            prompt += (f"\n\nYour previous answer was rejected.\nAnswer: {previous.text}\n"
                       f"Problem: {previous.verdict.reason}\nCheck again with tools and correct it.")
            made = [e for e in previous.evidence if self.tools.is_own(e.tool)]
            if made:  # without this, a second attempt would repeat the actions of the first
                prompt += "\n\nCalls you already made. Do not repeat an action that worked:\n" + "\n".join(
                    f"- {e.tool}({e.arguments}) returned{'' if e.ok else ' an ERROR'}: {e.result[:300]}" for e in made)
        tools = self.boxes.get(name, self.tools)
        system = WORKER if "file_search" in tools.names() else OWN_TOOLS_WORKER
        out: AgentResult = await self._agent(name, "worker", system, tools).run(prompt)
        # The verifier must see everything the worker was given, or it would reject values from it.
        known = previous.evidence if previous else [
            Evidence("earlier_subtask", r.subtask.task, r.text, not r.error) for r in earlier]
        evidence = known + out.evidence
        return Result(subtask, out.text, evidence, error="" if out.text else "worker gave no answer",
                      out_of_steps=out.out_of_steps)

    async def verify(self, result: Result) -> Verdict:
        if result.error:
            return Verdict(False, result.error)
        shown = "\n\n".join(f"{e.tool}({e.arguments}) returned{'' if e.ok else ' an ERROR'}:\n{e.result}"
                            for e in result.evidence) or "(no tool was used)"
        data = await self._agent("verifier", "verifier", VERIFIER).ask_json(
            f"TASK\n{result.subtask.task}\n\nEVIDENCE\n{shown}\n\nANSWER TO CHECK\n{result.text}",
            VERDICT_SCHEMA)
        # An unreadable verdict is not an approval.
        verdict = Verdict(data["ok"] is True, str(data["reason"])) if data else Verdict(
            False, "the verifier gave no readable verdict")
        self.trace.add("verdict", "verifier", task_id=result.subtask.id, ok=verdict.ok, reason=verdict.reason)
        return verdict

    async def write(self, request: str, results: list[Result]) -> str:
        if len(results) == 1:
            return results[0].text or results[0].error
        parts = "\n\n".join(f"[{r.status}] {r.subtask.task}\n{r.text or r.error}" for r in results)
        return (await self._agent("planner", "planner", WRITER).run(
            f"REQUEST\n{request}\n\nRESULTS\n{parts}")).text


def check_plan(data: dict | None, limit: int) -> tuple[list[Subtask], str]:
    """Turn model output into a plan that can run, or say what is wrong with it."""
    if not data or not isinstance(data["subtasks"], list) or not data["subtasks"]:
        return [], "no readable plan"
    plan: list[Subtask] = []
    for item in data["subtasks"]:
        if not isinstance(item, dict) or not str(item.get("task") or "").strip():
            return [], "a subtask has no task text"
        needs = item.get("depends_on") or []
        plan.append(Subtask(str(item.get("id", len(plan) + 1)), str(item["task"]),
                            [str(d) for d in needs] if isinstance(needs, list) else [str(needs)]))
    if len(plan) > limit:
        return [], f"{len(plan)} subtasks is over the limit of {limit}"
    ids = {s.id for s in plan}
    if len(ids) < len(plan):
        return [], "two subtasks share an id"
    if any(set(s.depends_on) - ids for s in plan):
        return [], "a subtask depends on one that does not exist"
    ordered: list[Subtask] = []
    while len(ordered) < len(plan):
        have = {s.id for s in ordered}
        ready = [s for s in plan if s.id not in have and set(s.depends_on) <= have]
        if not ready:
            return [], "subtasks depend on each other in a circle"
        ordered += ready
    return ordered, ""
