"""The bundled MCP server: file tools that cannot leave one workspace folder.

Agents start it themselves. To use it from another MCP client, run
`python -m agentfoundry.mcp_server` with FOUNDRY_WORKSPACE set.
"""
from __future__ import annotations

import os
from fnmatch import fnmatchcase
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ROOT = Path(os.environ.get("FOUNDRY_WORKSPACE", ".")).resolve()
SKIP = {".git", ".venv", "node_modules", "__pycache__", ".foundry"}
MAX_HITS = 100

app = MCPServer("agentfoundry-workspace", log_level="WARNING")


def inside(path: str) -> Path:
    """Resolve a path, following links, and refuse anything outside the workspace."""
    full = (ROOT / path).resolve()
    if not full.is_relative_to(ROOT):
        raise ToolError(f"{path!r} is outside the workspace")
    return full


def files(pattern: str) -> list[Path]:
    """Files whose name or path matches a glob. Ignores case, so it acts the same on every system."""
    pattern = pattern.replace("\\", "/")
    if pattern.startswith("/") or ".." in pattern.split("/"):
        raise ToolError("pattern must stay inside the workspace")
    glob = pattern.lower().replace("**/", "")
    found = {}
    for folder, subfolders, names in os.walk(ROOT):
        subfolders[:] = [d for d in subfolders if d not in SKIP]
        for name in names:
            path = Path(folder, name)
            relative = path.relative_to(ROOT).as_posix()
            if (fnmatchcase(name.lower(), glob) or fnmatchcase(relative.lower(), glob)) \
                    and path.resolve().is_relative_to(ROOT):
                found[relative] = path
    return [found[r] for r in sorted(found)]


@app.tool()
def file_search(pattern: str = "*") -> str:
    """List files in the workspace. Use '*' to list everything, a glob such as '*.csv', or plain
    words such as 'sales north' to list files whose folder or name contains any of them."""
    if any(c in pattern for c in "*?["):
        found = files(pattern)
    else:
        inside(pattern)
        wanted = pattern.lower().replace("\\", "/").split()
        found = [p for p in files("*") if any(w in p.relative_to(ROOT).as_posix().lower() for w in wanted)]
    if not found:
        return f"No file matches {pattern!r}. Use '*' to list every file."
    names = [p.relative_to(ROOT).as_posix() for p in found]
    more = f"\n[{len(names) - MAX_HITS} more]" if len(names) > MAX_HITS else ""
    return "\n".join(names[:MAX_HITS]) + more


@app.tool()
def text_search(text: str, pattern: str = "*") -> str:
    """Find lines in workspace files that contain this exact text, ignoring case. Returns file:line: text."""
    hits = []
    for path in files(pattern):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        name = path.relative_to(ROOT).as_posix()
        hits += [f"{name}:{n}: {line.strip()}" for n, line in enumerate(lines, 1)
                 if text.lower() in line.lower()]
        if len(hits) >= MAX_HITS:
            return "\n".join(hits[:MAX_HITS]) + "\n[more matches not shown]"
    return "\n".join(hits) or f"No line contains {text!r}. Try one shorter word, or list files with file_search."


@app.tool()
def read_file(path: str) -> str:
    """Read one text file from the workspace. Use the path exactly as file_search returned it."""
    full = inside(path)
    if not full.is_file():
        raise ToolError(f"no file at {path!r}; use file_search to list files")
    try:
        return full.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{path!r} is not a text file") from None


@app.tool()
def save_file(path: str, content: str) -> str:
    """Write a text file in the workspace, replacing it if it exists."""
    full = inside(path)
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content, encoding="utf-8")
    return f"Saved {full.relative_to(ROOT).as_posix()} ({len(content)} characters)"


if __name__ == "__main__":
    app.run("stdio")
