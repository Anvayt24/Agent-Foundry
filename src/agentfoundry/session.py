"""Puts a run together: model, tools, stores and trace, opened and closed in one place."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .llm import LLM, ChatClient
from .roles import Kit
from .store import Embedder, Store
from .suite import AgentSpec, Suite
from .tools import Toolbox, connect, file_server, own_servers, store_tools
from .trace import Trace


def embedder(settings: Settings, llm: LLM) -> Embedder | None:
    if not settings.embed_model or not isinstance(llm, ChatClient):
        return None
    return lambda texts: llm.embed(texts, settings.embed_model)


@asynccontextmanager
async def open_kit(settings: Settings, llm: LLM, workspace: Path, trace: Trace,
                   store_path: Path | str = ":memory:", suite: Suite | None = None,
                   workers: int = 1) -> AsyncIterator[Kit]:
    """With a suite, the agents get its rules, tools and knowledge. Without one, just the bundled tools."""
    failure: Exception | None = None
    async with AsyncExitStack() as stack:
        try:
            store = Store(store_path, embedder(settings, llm))
            stack.callback(store.close)
            if suite and suite.knowledge:
                await store.ingest(suite.knowledge)
            spec = suite.agent if suite else AgentSpec()
            boxes = await _toolboxes(stack, settings, workspace, store, suite, spec, workers)
            yield Kit(settings, llm, boxes[0], trace, spec.instructions,
                      {f"worker-{n}": box for n, box in enumerate(boxes, 1)} if len(boxes) > 1 else {},
                      spec.per_worker)
        except Exception as e:
            failure = e  # raised below: inside the stack, MCP would wrap it in exception groups
    if failure:
        raise failure


async def _toolboxes(stack: AsyncExitStack, settings: Settings, workspace: Path, store: Store,
                     suite: Suite | None, spec: AgentSpec, workers: int) -> list[Toolbox]:
    """One toolbox that everyone shares, or one per worker if a server cannot be shared."""
    servers = own_servers(suite, workspace) if suite else {}
    if unknown := set(spec.per_worker) - set(servers):
        raise ValueError(f"agent.toml: per_worker lists {', '.join(sorted(unknown))}, but the servers are "
                         f"{', '.join(servers) or 'none'}")
    builtin = store_tools(store)
    if spec.builtin_tools:
        builtin = await connect(stack, "workspace", file_server(workspace), own=False) + builtin
    else:
        builtin = [t for t in builtin if t.name == "search_knowledge"]
    shared = {name: await connect(stack, name, target) for name, target in servers.items()
              if name not in spec.per_worker}
    boxes = []
    for _ in range(workers if spec.per_worker else 1):
        box = Toolbox(builtin, settings.max_tool_result, settings.tool_timeout)
        for name, target in servers.items():
            for tool in shared[name] if name in shared else await connect(stack, name, target):
                box.add(replace(tool, name=f"{name}_{tool.name}") if box.has(tool.name) else tool)
        if spec.use_tools:
            box.keep_only(spec.use_tools)
        boxes.append(box)
    return boxes
