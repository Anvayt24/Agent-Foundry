"""A fake model that answers by role, so tests need no key and no network."""
import asyncio
import json

import pytest

from agentfoundry.config import Settings
from agentfoundry.llm import Reply, ToolCall
from agentfoundry.roles import Kit
from agentfoundry.tools import Tool, Toolbox
from agentfoundry.trace import Trace


def role_of(messages):
    system = messages[0]["content"]
    for start, role in (("You split", "planner"), ("You complete", "worker"), ("You check", "verifier"),
                        ("You write", "writer")):
        if system.startswith(start):
            return role
    raise AssertionError(system)


def use(name, **args):
    return Reply(tool_calls=[ToolCall("c1", name, json.dumps(args))], tokens_in=10, tokens_out=5)


def say(text):
    return Reply(text if isinstance(text, str) else json.dumps(text), tokens_in=10, tokens_out=5)


OK, NO = {"reason": "matches", "ok": True}, {"reason": "value 7 is not in the evidence", "ok": False}


class FakeLLM:
    """Each role is a function of the messages, or a list of replies used in order."""

    def __init__(self, **roles):
        self.roles, self.calls = {"verifier": lambda m: say(OK), **roles}, []

    async def chat(self, messages, *, model, tools=None, schema=None):
        role = role_of(messages)
        self.calls.append((role, model, [dict(m) for m in messages]))
        script = self.roles[role]
        reply = script.pop(0) if isinstance(script, list) else script(messages)
        if asyncio.iscoroutine(reply):
            reply = await reply
        if isinstance(reply, Exception):
            raise reply
        return reply

    def prompts(self, role):
        return [m[1]["content"] for r, _, m in self.calls if r == role]


@pytest.fixture
def kit():
    def make(llm, **settings):
        async def lookup(key: str) -> str:
            return {"a": "alpha is 1", "b": "beta is 2"}[key]
        params = {"type": "object", "required": ["key"], "properties": {"key": {"type": "string"}}}
        return Kit(Settings(**settings), llm, Toolbox([Tool("lookup", "Look up", params, lookup)]), Trace())
    return make


def plan(*items):
    return say({"subtasks": [{"id": i, "task": t, "depends_on": d} for i, t, d in items]})
