"""Offers the functions in an agent folder's tools.py as tools. Runs as its own process, once per run.

Every public function defined in the file becomes a tool: its name, docstring and type hints are
what the model sees. It starts in the run's own copy of files/. Plain functions run one at a time,
so two workers cannot corrupt a file between them. `async def` functions may overlap.
"""
from __future__ import annotations

import contextlib
import functools
import importlib.util
import inspect
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

_one_at_a_time = threading.Lock()


def load(path: Path) -> list[Callable]:
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("tools", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tools"] = module
    with contextlib.redirect_stdout(sys.stderr):  # stdout belongs to the protocol
        spec.loader.exec_module(module)
    return [f for name, f in vars(module).items()
            if inspect.isfunction(f) and f.__module__ == "tools" and not name.startswith("_")]


def reporting(fn: Callable) -> Callable:
    """Show the model why a call failed. MCP hides the message of any error but its own."""
    @contextlib.contextmanager
    def errors():
        try:
            yield
        except ToolError:
            raise
        except Exception as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def call(*args, **kwargs):
            with errors():
                return await fn(*args, **kwargs)
    else:
        @functools.wraps(fn)
        def call(*args, **kwargs):
            with errors(), _one_at_a_time:
                return fn(*args, **kwargs)
    return call


if __name__ == "__main__":
    app = MCPServer("tools", log_level="WARNING")
    for function in load(Path(sys.argv[1])):
        app.tool()(reporting(function))
    app.run("stdio")
