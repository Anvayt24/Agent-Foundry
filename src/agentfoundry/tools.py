"""Tools an agent can call: your own, the bundled file tools, and the shared knowledge and memory.

Yours can be functions in tools.py or any MCP server in mcp.json. Both arrive here the same way.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import Store
from .suite import Suite


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Awaitable[str]]
    useful: Callable[[], bool] = lambda: True  # offered to the model only while this is true
    own: bool = False  # from the agent folder, so a call may change something and its order may matter


@dataclass
class ToolResult:
    text: str
    ok: bool = True


class ToolError(RuntimeError):
    """A tool failed in a way the model should be told about."""


def root_cause(error: BaseException) -> BaseException:
    """A TaskGroup wraps errors in groups; find the one that started it."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


class Toolbox:
    def __init__(self, tools: list[Tool] = (), max_result: int = 6000, timeout: float = 120.0):
        self._tools: dict[str, Tool] = {}
        self.max_result, self.timeout = max_result, timeout
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"two tools are both called {tool.name!r}")
        self._tools[tool.name] = tool

    def has(self, name: str) -> bool:
        return name in self._tools

    def keep_only(self, names: list[str]) -> None:
        if unknown := set(names) - set(self._tools):
            raise ValueError(f"agent.toml: use_tools lists {', '.join(sorted(unknown))}, but the tools are "
                             f"{', '.join(self._tools)}")
        self._tools = {name: tool for name, tool in self._tools.items() if name in names}

    def is_own(self, name: str) -> bool:
        return name in self._tools and self._tools[name].own

    def _offered(self) -> list[Tool]:
        return [t for t in self._tools.values() if t.useful()]

    def names(self) -> list[str]:
        return [t.name for t in self._offered()]

    def specs(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}}
                for t in self._offered()]

    async def call(self, name: str, raw_args: str) -> ToolResult:
        """Never raises for a bad call: the model gets the error and can correct itself."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"No tool called {name!r}. Available: {', '.join(self.names())}", False)
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            return ToolResult(f"Arguments were not valid JSON: {e}", False)
        if not isinstance(args, dict):
            return ToolResult("Arguments must be a JSON object.", False)
        missing = [p for p in tool.parameters.get("required", []) if p not in args]
        if missing:
            return ToolResult(f"Missing required argument(s): {', '.join(missing)}", False)
        try:
            async with asyncio.timeout(self.timeout):
                text = await tool.fn(**args)
        except TimeoutError:
            return ToolResult(f"{name} did not finish within {self.timeout:g} seconds", False)
        except Exception as e:
            return ToolResult(f"{type(e).__name__}: {e}", False)
        if len(text) > self.max_result:
            text = text[:self.max_result] + f"\n[cut: {len(text) - self.max_result} more characters]"
        return ToolResult(text or "(empty result)")


def store_tools(store: Store) -> list[Tool]:
    def text_arg(name: str, description: str) -> dict:
        return {"type": "object", "required": [name],
                "properties": {name: {"type": "string", "description": description}}}

    async def search_knowledge(query: str) -> str:
        hits = await store.search("knowledge", query, k=4)
        return "\n\n".join(f"[{h.source}]\n{h.text}" for h in hits) or "Nothing relevant found."

    async def recall(query: str) -> str:
        hits = await store.search("memory", query, k=5)
        return "\n".join(f"- {h.text}" for h in hits) or "Nothing relevant in memory."

    async def remember(fact: str) -> str:
        await store.add("memory", [("agent", fact)])
        return f"Saved: {fact}"

    return [
        Tool("search_knowledge", "Search the knowledge base of ingested documents. Returns passages "
             "with their source file.", text_arg("query", "What to look for"), search_knowledge,
             useful=lambda: store.has("knowledge")),
        Tool("recall", "Search facts saved in shared memory by any agent, in this run or earlier.",
             text_arg("query", "What to look for"), recall, useful=lambda: store.has("memory")),
        Tool("remember", "Save one short fact to shared memory. Use only when asked to remember.",
             text_arg("fact", "One self-contained sentence"), remember),
    ]


# MCP passes a server only basic variables such as PATH, plus what is listed for it here, so no
# server sees your model's API key unless you hand it over.

def file_server(workspace: Path) -> Any:
    from mcp import StdioServerParameters
    return StdioServerParameters(command=sys.executable, args=["-m", "agentfoundry.mcp_server"],
                                 env={"FOUNDRY_WORKSPACE": str(workspace.resolve()), "PYTHONUTF8": "1"})


def own_servers(suite: Suite, workspace: Path) -> dict[str, Any]:
    """The servers an agent folder describes. They start in the run's own copy of its files."""
    from mcp import StdioServerParameters

    servers: dict[str, Any] = {}
    if (suite.root / "tools.py").is_file():
        env = {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"} | suite.allowed_env()
        servers["tools"] = StdioServerParameters(
            command=sys.executable, args=["-m", "agentfoundry.python_tools", str(suite.root / "tools.py")],
            env=env, cwd=workspace)
    config = suite.root / "mcp.json"
    if config.is_file():
        known = os.environ | {"workspace": str(workspace), "agent": str(suite.root)}
        for name, spec in json.loads(config.read_text(encoding="utf-8"))["mcpServers"].items():
            if name in servers:
                raise ValueError(f"{config}: rename the server {name!r}; that name is used by tools.py")
            spec = _fill(spec, known, config)
            servers[name] = spec if "url" in spec else StdioServerParameters(
                command=spec["command"], args=spec.get("args", []), env=spec.get("env"), cwd=workspace)
    return servers


def _fill(value: Any, known: dict[str, str], where: Path) -> Any:
    """Replace ${workspace}, ${agent} and ${ANY_VARIABLE}, so keys and paths stay out of the file."""
    def one(match: re.Match) -> str:
        if match[1] not in known:
            raise ValueError(f"{where} uses ${{{match[1]}}}, which is not set")
        return known[match[1]]
    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", one, value)
    if isinstance(value, list):
        return [_fill(v, known, where) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, known, where) for k, v in value.items()}
    return value


async def connect(stack: AsyncExitStack, name: str, target: Any, own: bool = True) -> list[Tool]:
    """Start one MCP server and list its tools. It stays open until `stack` closes."""
    from mcp import Client

    tools: list[Tool] = []
    try:
        if isinstance(target, dict):  # a server on the network
            import httpx2
            from mcp.client.streamable_http import streamable_http_client
            http = await stack.enter_async_context(httpx2.AsyncClient(
                headers=target.get("headers"), timeout=300))
            target = streamable_http_client(target["url"], http_client=http)
        client = await stack.enter_async_context(Client(target))
        cursor = None
        while True:
            page = await client.list_tools(cursor=cursor)
            tools += [Tool(t.name, t.description or t.name, t.input_schema, _caller(client, t.name), own=own)
                      for t in page.tools]
            cursor = page.next_cursor
            if not cursor:
                return tools
    except Exception as e:
        raise ToolError(f"tool server {name!r} did not start: {root_cause(e)}. "
                        "Anything it printed is shown above.") from e


def _caller(client: Any, name: str) -> Callable[..., Awaitable[str]]:
    async def call(**args: Any) -> str:
        result = await client.call_tool(name, args)
        text = "\n".join(getattr(part, "text", f"[{part.type}]") for part in result.content)
        if result.is_error:
            raise ToolError(text)
        return text
    return call
