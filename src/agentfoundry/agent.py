"""One agent: a system prompt, a model, some tools, and a loop with nothing hidden in it."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from .llm import LLM, Reply
from .tools import Toolbox
from .trace import Trace


@dataclass
class Evidence:
    """What a tool really returned, kept so the verifier can check claims against it."""
    tool: str
    arguments: str
    result: str
    ok: bool


@dataclass
class AgentResult:
    text: str
    evidence: list[Evidence] = field(default_factory=list)
    out_of_steps: bool = False


@dataclass
class Agent:
    name: str
    system: str
    llm: LLM
    model: str
    trace: Trace
    tools: Toolbox | None = None
    max_steps: int = 8

    async def _chat(self, messages: list[dict], **kwargs: Any) -> Reply:
        started = self.trace.now()
        reply = await self.llm.chat(messages, model=self.model, **kwargs)
        self.trace.add("llm_call", self.name, started=started, model=self.model, text=reply.text,
                       tool_calls=[c.name for c in reply.tool_calls], tokens_in=reply.tokens_in,
                       tokens_out=reply.tokens_out)
        return reply

    def _opening(self, prompt: str) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]

    async def run(self, prompt: str) -> AgentResult:
        """Call the model, run the tools it asks for, repeat until it answers in plain text."""
        messages, evidence = self._opening(prompt), []
        specs = self.tools.specs() if self.tools else None
        for _ in range(self.max_steps):
            reply = await self._chat(messages, tools=specs)
            if not reply.tool_calls:
                return AgentResult(reply.text, evidence)
            messages.append({"role": "assistant", "content": reply.text or None,
                             "tool_calls": [c.as_message() for c in reply.tool_calls]})
            if any(self.tools.is_own(c.name) for c in reply.tool_calls):
                # These may change something, such as a click and then a submit, so keep their order.
                results = [await self._use(c.name, c.arguments) for c in reply.tool_calls]
            else:
                results = await asyncio.gather(*(self._use(c.name, c.arguments) for c in reply.tool_calls))
            for call, item in zip(reply.tool_calls, results, strict=True):
                content = item.result
                # Repeating one of your own tools can be right, such as adding a second mug, unless it failed.
                if item in evidence and not (item.ok and self.tools.is_own(call.name)):
                    content = ("You already made this exact call, and the result is the same as above. "
                               "Do something different, or give your answer.")
                else:
                    evidence.append(item)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        messages.append({"role": "user", "content": "You have no tool calls left. Answer now from what "
                                                    "you found, and say what is missing."})
        return AgentResult((await self._chat(messages)).text, evidence, out_of_steps=True)

    async def _use(self, name: str, arguments: str) -> Evidence:
        started = self.trace.now()
        result = await self.tools.call(name, arguments)
        self.trace.add("tool_call", self.name, started=started, tool=name, arguments=arguments,
                       result=result.text, ok=result.ok)
        return Evidence(name, arguments, result.text, result.ok)

    async def ask_json(self, prompt: str, schema: dict) -> dict | None:
        """Get a JSON object with the schema's required keys, retrying once. None if both fail."""
        messages = self._opening(prompt)
        for _ in range(2):
            reply = await self._chat(messages, schema=schema)
            data = find_json(reply.text)
            if data is not None and all(key in data for key in schema["required"]):
                return data
            messages += [{"role": "assistant", "content": reply.text[:500] or "(empty)"},
                         {"role": "user", "content": "Reply with only a JSON object with the keys: "
                                                     + ", ".join(schema["required"])}]
        return None


def find_json(text: str) -> dict | None:
    """First JSON object in the text, whatever surrounds it (prose, code fences, braces in strings)."""
    decoder = json.JSONDecoder()
    at = text.find("{")
    while at != -1:
        try:
            value, _ = decoder.raw_decode(text, at)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value, dict):
                return value
        at = text.find("{", at + 1)
    return None
