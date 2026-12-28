"""An agent folder describes one agent and its exam. Nothing here knows what kind of agent it is.

  tasks.toml   the jobs, and how to tell whether each was done
  agent.toml   optional: the agent's rules and limits (see AgentSpec)
  files/       optional: what every run starts from; each run gets a fresh copy
  knowledge/   optional: documents to search
  tools.py     optional: your own tools, as Python functions
  mcp.json     optional: tools from any MCP server

Grading is text matching or your own script, not another model's opinion, so a score means the
same thing every time.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .config import Settings

STARTER = Path(__file__).parent / "starter"
CHECKS = {"contains", "any_of", "excludes", "file", "file_contains", "check"}
MODEL_KEYS = {"GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"}
SCRIPT_TIMEOUT = 120  # seconds for one setup or check script


@dataclass
class Task:
    id: str
    kind: str
    prompt: str
    contains: list[str] = field(default_factory=list)       # every one must appear
    any_of: list[str] = field(default_factory=list)         # at least one must appear
    excludes: list[str] = field(default_factory=list)       # none may appear
    file: str = ""                                          # this file must exist afterwards
    file_contains: list[str] = field(default_factory=list)  # and contain all of these
    file_excludes: list[str] = field(default_factory=list)  # and none of these
    check: str = ""                                         # a command: exit code 0 is a pass

    def problems(self, answer: str, workspace: Path) -> list[str]:
        """Why the text checks fail. An empty list is a pass. Suite.grade also runs `check`."""
        out = [f"missing {x!r}" for x in self.contains if not mentions(answer, x)]
        if self.any_of and not any(mentions(answer, x) for x in self.any_of):
            out.append(f"none of {self.any_of}")
        out += [f"should not say {x!r}" for x in self.excludes if mentions(answer, x)]
        if self.file:
            path = workspace / self.file
            text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
            if text is None:
                out.append(f"{self.file} was not created")
            else:
                out += [f"{self.file} is missing {x!r}" for x in self.file_contains if not mentions(text, x)]
                out += [f"{self.file} should not have {x!r}" for x in self.file_excludes if mentions(text, x)]
        return out


def mentions(text: str, wanted: str) -> bool:
    """Whole-value match, ignoring case and thousands separators: '42' is not found in '1420'."""
    def plain(s: str) -> str:
        return re.sub(r"(?<=\d),(?=\d{3}\b)", "", s.lower())
    return re.search(rf"(?<![\w.]){re.escape(plain(wanted))}(?!\w|\.\d)", plain(text)) is not None


@dataclass
class AgentSpec:
    """What agent.toml can say. Everything is optional."""
    instructions: str = ""      # the agent's rules, given to every role in every architecture
    builtin_tools: bool = True  # offer the bundled file and memory tools
    use_tools: list[str] = field(default_factory=list)   # offer only these tools; empty means all
    per_worker: list[str] = field(default_factory=list)  # servers each worker needs its own copy of
    setup: str = ""             # a command run in the fresh files before every run
    env: list[str] = field(default_factory=list)  # variables that tools.py and your scripts may see
    max_steps: int = 0          # these three replace the setting of the same name; 0 keeps it
    max_tool_result: int = 0
    tool_timeout: float = 0


@dataclass
class Suite:
    root: Path
    tasks: list[Task]
    agent: AgentSpec = field(default_factory=AgentSpec)

    @property
    def files(self) -> Path:
        return self.root / "files"

    @property
    def knowledge(self) -> Path | None:
        path = self.root / "knowledge"
        return path if path.is_dir() else None

    def settings(self, settings: Settings) -> Settings:
        limits = {name: getattr(self.agent, name) for name in ("max_steps", "max_tool_result", "tool_timeout")}
        return replace(settings, **{name: value for name, value in limits.items() if value})

    def allowed_env(self) -> dict[str, str]:
        """The variables agent.toml says tools and scripts may see."""
        if missing := [name for name in self.agent.env if name not in os.environ]:
            raise ValueError(f"agent.toml lists {', '.join(missing)} under env, but it is not set")
        return {name: os.environ[name] for name in self.agent.env}

    def fingerprint(self) -> str:
        """Changes when anything in the folder changes, so old results are never mixed with new ones."""
        digest = hashlib.sha256()
        for path in sorted(p for p in self.root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            digest.update(path.relative_to(self.root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
        return digest.hexdigest()[:16]

    @asynccontextmanager
    async def fresh_files(self) -> AsyncIterator[Path]:
        """A new copy of files/, after setup, deleted when the run ends."""
        with tempfile.TemporaryDirectory(prefix="foundry-", ignore_cleanup_errors=True) as tmp:
            workspace = Path(tmp).resolve() / "files"
            if self.files.is_dir():
                shutil.copytree(self.files, workspace)
            else:
                workspace.mkdir()
            if self.agent.setup:
                ok, reason = await self._script(self.agent.setup, workspace)
                if not ok:
                    raise ValueError(f"setup failed ({self.agent.setup}): {reason}")
            yield workspace

    async def grade(self, task: Task, answer: str, workspace: Path, calls: list[dict[str, Any]]) -> list[str]:
        """Why the task was not done. An empty list is a pass."""
        problems = task.problems(answer, workspace)
        if task.check:
            ok, reason = await self._script(task.check, workspace,
                                            {"task": task.id, "answer": answer, "calls": calls})
            problems += [] if ok else [reason]
        return problems

    async def _script(self, line: str, workspace: Path, given: dict | None = None) -> tuple[bool, str]:
        """Run a command from tasks.toml or agent.toml. It starts in the run's own files, and paths to
        scripts are looked up in the agent folder, where the agent cannot see or change them."""
        words = shlex.split(line)
        program = sys.executable if words[0] in ("python", "python3") else shutil.which(words[0])
        if not program:
            raise ValueError(f"cannot run {line!r}: there is no program called {words[0]!r}")
        args = [str(self.root / w) if (self.root / w).is_file() else w for w in words[1:]]
        env = {k: v for k, v in os.environ.items() if k not in MODEL_KEYS}  # it may run code the agent wrote
        env |= {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"} | self.allowed_env()

        def run() -> tuple[bool, str]:
            try:
                done = subprocess.run([program, *args], cwd=workspace, env=env, capture_output=True, text=True,
                                      input=json.dumps(given or {}), encoding="utf-8", errors="replace",
                                      timeout=SCRIPT_TIMEOUT)
            except subprocess.TimeoutExpired:
                return False, f"{line!r} did not finish within {SCRIPT_TIMEOUT}s"
            said = (done.stderr.strip() or done.stdout.strip()).splitlines()
            return done.returncode == 0, (said[-1][:300] if said else f"{line!r} exited with {done.returncode}")
        return await asyncio.to_thread(run)


def _check_script_exists(root: Path, where: str, line: str) -> None:
    """A mistyped script name would look like a failed task in every run, so catch it before the first."""
    for word in shlex.split(line)[1:]:
        if word.endswith(".py") and not (root / word).is_file() and not (root / "files" / word).is_file():
            raise ValueError(f"{where}: there is no {word} in {root}")


def _load_agent(root: Path) -> AgentSpec:
    path = root / "agent.toml"
    if not path.is_file():
        return AgentSpec()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    known = asdict(AgentSpec())
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"{path}: unknown setting {key!r}. Choose from {', '.join(known)}")
        wanted = (int, float) if type(known[key]) in (int, float) else type(known[key])
        if not isinstance(value, wanted) or (isinstance(value, bool) and wanted is not bool):
            raise ValueError(f"{path}: {key} should look like {known[key]!r}, not {value!r}")
    spec = AgentSpec(**data)
    _check_script_exists(root, "agent.toml setup", spec.setup)
    return spec


def load_suite(root: Path) -> Suite:
    if not (root / "tasks.toml").is_file():
        raise FileNotFoundError(f"no tasks.toml in {root}")
    root = root.resolve()
    data = tomllib.loads((root / "tasks.toml").read_text(encoding="utf-8"))
    tasks = []
    for number, row in enumerate(data.get("task", []), 1):
        try:
            task = Task(**row)
        except TypeError as e:
            raise ValueError(f"{root / 'tasks.toml'}, task {number}: {e}") from None
        if not any(getattr(task, check) for check in CHECKS):
            raise ValueError(f"{root / 'tasks.toml'}, task {task.id!r} has nothing to grade")
        _check_script_exists(root, f"tasks.toml, task {task.id!r}", task.check)
        tasks.append(task)
    if not tasks:
        raise ValueError(f"{root / 'tasks.toml'} has no [[task]] entries")
    if len({t.id for t in tasks}) < len(tasks):
        raise ValueError(f"{root / 'tasks.toml'} uses the same task id twice")
    return Suite(root, tasks, _load_agent(root))
