import asyncio
import json
from contextlib import AsyncExitStack

import pytest

from agentfoundry.store import Store, chunk
from agentfoundry.tools import Toolbox, connect, file_server, store_tools


def call_all(workspace, calls):
    """Real MCP: starts the bundled server as a subprocess and talks to it over stdio."""
    async def go():
        async with AsyncExitStack() as stack:
            box = Toolbox(await connect(stack, "workspace", file_server(workspace)))
            return box.names(), [await box.call(name, json.dumps(args)) for name, args in calls]
    return asyncio.run(go())


def test_workspace_tools_work_and_cannot_leave_the_workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("Port = 8443\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    names, out = call_all(ws, [
        ("file_search", {"pattern": "*.txt"}), ("text_search", {"text": "port"}), ("read_file", {"path": "a.txt"}),
        ("save_file", {"path": "new/b.txt", "content": "é"}), ("read_file", {"path": "missing.txt"}),
        ("read_file", {"path": "../secret.txt"}), ("read_file", {"path": str(tmp_path / "secret.txt")}),
        ("save_file", {"path": "../out.txt", "content": "x"}), ("file_search", {"pattern": "../*"}),
        ("text_search", {"text": "secret", "pattern": "../*.txt"}), ("file_search", {"pattern": "../secret"})])
    _, words = call_all(ws, [("file_search", {"pattern": "new things"}), ("file_search", {"pattern": "zzz"})])
    assert words[0].text == "new/b.txt" and "No file matches" in words[1].text
    assert names == ["file_search", "text_search", "read_file", "save_file"]
    good, missing, escapes = out[:4], out[4], out[5:]
    assert [r.text.strip() for r in good[:3]] == ["a.txt", "a.txt:1: Port = 8443", "Port = 8443"]
    assert good[3].ok and (ws / "new/b.txt").read_text(encoding="utf-8") == "é"
    assert not missing.ok and "use file_search" in missing.text
    assert not any(r.ok for r in escapes)
    assert all("outside the workspace" in r.text or "inside the workspace" in r.text for r in escapes)
    assert not (tmp_path / "out.txt").exists()


def test_long_results_are_cut_and_say_so():
    from agentfoundry.tools import Tool

    async def big():
        return "x" * 9000
    out = asyncio.run(Toolbox([Tool("big", "", {}, big)]).call("big", "{}"))
    assert out.text.endswith("[cut: 3000 more characters]")


def test_knowledge_search_ranks_and_reingest_replaces(tmp_path):
    doc = tmp_path / "docs"
    doc.mkdir()
    (doc / "refund.md").write_text("Refunds are allowed within 45 days.", encoding="utf-8")
    (doc / "travel.md").write_text("Hotels are covered up to 130 euros.", encoding="utf-8")

    async def go():
        store = Store(tmp_path / "s.db")
        assert await store.ingest(doc) == (2, 2)
        (doc / "refund.md").write_text("Refunds are allowed within 60 days.", encoding="utf-8")
        await store.ingest(doc)
        hits = await store.search("knowledge", "how many days for a refund?")
        assert (hits[0].source, hits[0].text) == ("refund.md", "Refunds are allowed within 60 days.")
        assert not any("45" in h.text for h in hits)
        assert await store.search("knowledge", "zebra") == []
        store.close()
    asyncio.run(go())


def test_memory_outlives_the_run_and_is_separate_from_knowledge(tmp_path):
    async def go():
        first = Store(tmp_path / "s.db")
        await Toolbox(store_tools(first)).call("remember", '{"fact": "Anna prefers metric units"}')
        first.close()
        second = Store(tmp_path / "s.db")
        box = Toolbox(store_tools(second))
        assert "metric" in (await box.call("recall", '{"query": "which units does Anna like"}')).text
        assert "Nothing" in (await box.call("search_knowledge", '{"query": "units"}')).text
        second.close()
    asyncio.run(go())


def test_search_tools_are_offered_only_once_there_is_something_to_find():
    async def go():
        box = Toolbox(store_tools(Store()))
        assert box.names() == ["remember"]
        await box.call("remember", '{"fact": "x"}')
        return box.names(), [s["function"]["name"] for s in box.specs()]
    assert asyncio.run(go()) == (["recall", "remember"], ["recall", "remember"])


def test_embeddings_find_a_paraphrase_that_keywords_miss():
    async def embed(texts):
        return [[1.0, 0.0] if "car" in t or "automobile" in t else [0.0, 1.0] for t in texts]

    async def go(embedder):
        store = Store(embed=embedder)
        await store.add("knowledge", [("a", "the car is red"), ("b", "bread is baked")])
        return [h.source for h in await store.search("knowledge", "automobile", k=1)]
    assert asyncio.run(go(None)) == [] and asyncio.run(go(embed)) == ["a"]


@pytest.mark.parametrize("size", [20, 100])
def test_chunks_keep_all_text_within_the_size(size):
    text = "one two three\n\n" + "x" * 50 + "\n\nlast"
    parts = chunk(text, size)
    assert all(len(p) <= size for p in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())
