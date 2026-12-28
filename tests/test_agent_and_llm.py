import asyncio
import json
from pathlib import Path

import httpx
import pytest
from conftest import FakeLLM, say, use

from agentfoundry.agent import find_json
from agentfoundry.config import Settings
from agentfoundry.llm import Cassette, ChatClient, LLMError, ModelUnavailable, Reply, ToolCall
from agentfoundry.roles import Subtask


def work(kit, llm, **settings):
    return asyncio.run(kit(llm, **settings).work(Subtask("1", "t"), {}))


def test_tool_errors_go_back_to_the_model(kit):
    llm = FakeLLM(worker=[use("nope"), use("lookup"), use("lookup", key="zzz"), use("lookup", key="a"), say("1")])
    out = work(kit, llm)
    assert out.text == "1"
    assert [e.ok for e in out.evidence] == [False, False, False, True]
    assert "No tool called 'nope'" in out.evidence[0].result and "Missing required" in out.evidence[1].result


def test_a_repeated_call_is_pointed_out(kit):
    llm = FakeLLM(worker=[use("lookup", key="a"), use("lookup", key="a"), say("1")])
    out = work(kit, llm)
    seen = [m["content"] for m in llm.calls[-1][2] if m["role"] == "tool"]
    assert seen[0] == "alpha is 1" and len(out.evidence) == 1
    assert "already made this exact call" in seen[1] and "alpha" not in seen[1]


def test_agent_that_never_stops_calling_tools_is_stopped(kit):
    def worker(messages):
        return say("partial") if "no tool calls left" in messages[-1]["content"] else use("lookup", key="a")
    llm = FakeLLM(worker=worker)
    assert work(kit, llm, max_steps=3).text == "partial"
    assert len(llm.calls) == 4


@pytest.mark.parametrize("text,want", [
    ('Plan: {"a": "read {name}"} done', {"a": "read {name}"}), ('```json\n{"a": 1}\n```', {"a": 1}),
    ('{oops} {"a": 1}', {"a": 1}), ("none", None), ("[1]", None)])
def test_find_json(text, want):
    assert find_json(text) == want


def test_a_huge_unreadable_reply_does_not_flood_the_retry(kit):
    llm = FakeLLM(worker=lambda m: say("a"), verifier=[say("x" * 50_000), say({"reason": "fine", "ok": True})])
    k = kit(llm)
    assert asyncio.run(k.verify(asyncio.run(k.work(Subtask("1", "t"), {})))).ok
    assert len(llm.calls[-1][2][2]["content"]) == 500


def client(handler, **kw):
    return ChatClient(Settings(base_url="http://x/v1", api_key="k"), httpx.MockTransport(handler),
                      backoff=0, **kw)


def reply(content="hi", **message):
    return httpx.Response(200, json={"choices": [{"message": {"content": content, **message}}],
                                     "usage": {"prompt_tokens": 3, "completion_tokens": 2}})


def test_client_retries_then_succeeds_and_reads_tool_calls():
    seen = []

    def handler(request):
        seen.append(request)
        if len(seen) < 3:
            return httpx.Response(429, headers={"retry-after": "0"})
        return reply(None, tool_calls=[{"id": "1", "function": {"name": "f", "arguments": "{}"}}])
    out = asyncio.run(client(handler).chat([], model="m"))
    assert out.tool_calls == [ToolCall("1", "f", "{}")] and (out.tokens_in, out.tokens_out) == (3, 2)
    assert str(seen[0].url) == "http://x/v1/chat/completions" and seen[0].headers["authorization"] == "Bearer k"


def test_client_gives_up_with_a_clear_error_and_does_not_retry_a_bad_key():
    seen = []

    def handler(request):
        seen.append(1)
        return httpx.Response(401, text="bad key")
    with pytest.raises(LLMError, match="HTTP 401.*bad key"):
        asyncio.run(client(handler).chat([], model="m"))
    assert len(seen) == 1


def limited(quota, delay="0"):
    return httpx.Response(429, json=[{"error": {"code": 429, "details": [
        {"violations": [{"quotaId": quota, "quotaValue": "500"}]}, {"retryDelay": f"{delay}s"}]}}])


def test_a_rate_limit_is_waited_out_for_as_long_as_the_server_asks():
    replies = [limited("GenerateRequestsPerMinute", "0.01") for _ in range(8)] + [reply("ok")]
    c = client(lambda request: replies.pop(0))
    assert asyncio.run(c.chat([], model="m")).text == "ok" and 0.07 < c.waited < 5


def test_time_lost_to_a_call_that_was_never_answered_counts_as_waiting():
    async def handler(request):
        seen.append(1)
        await asyncio.sleep(0.05)
        if len(seen) == 1:
            raise httpx.ReadTimeout("no answer")
        return reply("ok")
    seen = []
    c = client(handler)
    assert asyncio.run(c.chat([], model="m")).text == "ok" and 0.04 < c.waited < 5
    before = c.waited
    asyncio.run(c.chat([], model="m"))
    assert c.waited - before < 0.03, "a call that is answered the first time adds nothing"


def test_a_used_up_daily_quota_stops_at_once():
    seen = []

    def handler(request):
        seen.append(1)
        return limited("GenerateRequestsPerDay")
    with pytest.raises(ModelUnavailable, match="quota for m is used up .500 requests a day"):
        asyncio.run(client(handler).chat([], model="m"))
    assert len(seen) == 1


@pytest.mark.parametrize("refused,text", [("response_format", "bad request"), ("temperature", "no temperature"),
                                          ("max_tokens", "Use max_completion_tokens, not max_tokens")])
def test_client_drops_an_optional_setting_the_server_rejects_and_remembers(refused, text):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400, text=text) if refused in bodies[-1] else reply("{}")

    async def twice():
        c = client(handler)
        await c.chat([], model="m", schema={"type": "object"})
        await c.chat([], model="m", schema={"type": "object"})
    asyncio.run(twice())
    assert [refused in b for b in bodies] == [True, False, False]
    assert len({"temperature", "response_format", "max_tokens"} & set(bodies[-1])) == 2


def test_a_400_with_another_cause_is_still_reported_and_disables_nothing():
    c = client(lambda request: httpx.Response(400, text="context too long"))
    with pytest.raises(LLMError, match="context too long"):
        asyncio.run(c.chat([], model="m", schema={"type": "object"}))
    assert not c._refused


def test_provider_fields_on_a_tool_call_are_sent_back(kit):
    """Gemini 3 rejects the next request if its thought signature is missing."""
    bodies = []
    signed = {"id": "1", "type": "function", "function": {"name": "lookup", "arguments": '{"key": "a"}'},
              "extra_content": {"google": {"thought_signature": "sig"}}}

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply(None, tool_calls=[signed]) if len(bodies) == 1 else reply("alpha is 1")
    assert work(kit, client(handler)).text == "alpha is 1"
    assert bodies[1]["messages"][2]["tool_calls"] == [signed]


def test_api_key_is_not_in_repr():
    assert "secret" not in repr(Settings(api_key="secret"))


def test_cassette_replays_what_it_recorded(tmp_path):
    class Live:
        n = 0

        async def chat(self, messages, *, model, tools=None, schema=None):
            self.n += 1
            return Reply(f"r{self.n}", [ToolCall("1", "f", "{}")], 1, 2, 0.5)
    ask = [{"role": "user", "content": "q"}]

    async def talk(tape):
        return [await tape.chat(ask, model="m") for _ in range(2)]
    recorded = asyncio.run(talk(Cassette(tmp_path / "t.jsonl", Live())))
    assert asyncio.run(talk(Cassette(tmp_path / "t.jsonl"))) == recorded
    with pytest.raises(LLMError, match="no reply"):
        asyncio.run(Cassette(tmp_path / "t.jsonl").chat([], model="m"))


@pytest.mark.parametrize("env,url,model", [
    ({"GOOGLE_API_KEY": "g"}, "generativelanguage", "gemini-3.5-flash-lite"),
    ({"OPENAI_API_KEY": "o"}, "api.openai.com", "gpt-6-luna"),
    ({"LLM_BASE_URL": "http://h/v1/", "LLM_MODEL": "m", "GEMINI_API_KEY": "g"}, "http://h/v1", "m"),
    ({}, "localhost:11434", "qwen3:4b")])
def test_provider_is_chosen_from_the_environment(env, url, model, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "OPENAI_API_KEY", "LLM_BASE_URL",
                 "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FOUNDRY_HOME", "")
    s = Settings.load()
    assert url in s.base_url and s.model == model
    assert s.home == Path(".foundry"), "an empty setting is the same as none"
