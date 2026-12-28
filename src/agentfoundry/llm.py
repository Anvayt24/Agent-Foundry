"""One small client for any OpenAI-compatible chat endpoint.

Gemini, OpenAI, Ollama, llama.cpp, LM Studio, Groq and OpenRouter all speak this format, so
switching provider is a change of URL. `Cassette` records real replies and plays them back,
which makes a run repeatable without a key.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from .config import Settings


class LLMError(RuntimeError):
    """The model could not be reached, or refused the request."""


class ModelUnavailable(LLMError):
    """No connection, a bad key or a used-up quota. This says nothing about the agents, so it must
    never be counted as a job they failed."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text, exactly as the model wrote it
    extra: dict[str, Any] = field(default_factory=dict)  # provider fields to send back untouched

    def as_message(self) -> dict[str, Any]:
        """The call as it must appear in the next request.

        `extra` matters: Gemini 3 puts a thought signature there and rejects a call without it.
        """
        return {"id": self.id, "type": "function", **self.extra,
                "function": {"name": self.name, "arguments": self.arguments}}


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0


class LLM(Protocol):
    async def chat(self, messages: list[dict], *, model: str, tools: list[dict] | None = None,
                   schema: dict | None = None) -> Reply: ...


def _wait_asked_for(response: httpx.Response) -> float | None:
    """Most providers say how long to wait in a header. Gemini says it in the body."""
    found = re.fullmatch(r"([\d.]+)", response.headers.get("retry-after", "")) or re.search(
        r'"retryDelay":\s*"([\d.]+)s"', response.text)
    return float(found[1]) if found else None


class ChatClient:
    RETRY = {408, 429, 500, 502, 503, 504}
    UNAVAILABLE = RETRY | {401, 403, 404}
    LIMIT_TRIES = 12  # a rate limit always passes, so be patient with it

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None,
                 retries: int = 4, backoff: float = 1.0):
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self._http = httpx.AsyncClient(base_url=settings.base_url, headers=headers,
                                       timeout=settings.timeout, transport=transport)
        self._url = settings.base_url
        self._optional = {"temperature": settings.temperature, "max_tokens": settings.max_output}
        self._retries, self._backoff = retries, backoff
        self._refused: set[str] = set()  # optional settings this server turned out not to accept
        self.waited = 0.0  # seconds lost to rate limits and to calls that failed or were never answered

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _post(self, path: str, body: dict) -> dict:
        attempt = limited = 0
        began = time.monotonic()
        while True:
            sent = time.monotonic()
            last = attempt >= self._retries
            try:
                response = await self._http.post(path, json=body)
            except httpx.TransportError as e:
                if last or isinstance(e, httpx.ConnectError):
                    raise ModelUnavailable(f"cannot reach {self._url}: {e or type(e).__name__}") from e
                await asyncio.sleep(self._backoff * 2**attempt)
                attempt += 1
                continue
            if response.is_success:
                self.waited += sent - began
                return response.json()
            asked = _wait_asked_for(response)
            if response.status_code == 429:
                if re.search("PerDay|insufficient_quota", response.text):
                    limit = re.search(r'"quotaValue":\s*"(\d+)"', response.text)
                    raise ModelUnavailable(f"the quota for {body.get('model')} is used up"
                                           + (f" ({limit[1]} requests a day)" if limit else ""))
                if self._retries and limited < self.LIMIT_TRIES:
                    # A second more than asked, because the limit is often counted per clock minute.
                    wait = min(self._backoff * 2**limited if asked is None else asked + self._backoff, 90)
                    await asyncio.sleep(wait)
                    limited += 1
                    continue
            elif response.status_code in self.RETRY and not last:
                await asyncio.sleep(min(self._backoff * 2**attempt if asked is None else asked, 60))
                attempt += 1
                continue
            kind = ModelUnavailable if response.status_code in self.UNAVAILABLE else LLMError
            raise kind(f"HTTP {response.status_code} from {self._url}: {response.text[:400]}")

    async def chat(self, messages, *, model, tools=None, schema=None) -> Reply:
        body: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            body["tools"] = tools
        optional: dict[str, Any] = dict(self._optional)
        if schema:
            optional["response_format"] = {"type": "json_schema",
                                           "json_schema": {"name": "reply", "schema": schema}}
        optional = {k: v for k, v in optional.items() if k not in self._refused}
        start = time.perf_counter()
        data = await self._post_flexibly(body, optional)
        if not data.get("choices"):
            raise LLMError(f"no choices in reply from {self._url}: {str(data)[:300]}")
        message, usage = data["choices"][0]["message"], data.get("usage") or {}
        calls = [ToolCall(c.get("id") or f"call_{i}", c["function"]["name"],
                          c["function"].get("arguments") or "{}",
                          {k: v for k, v in c.items() if k not in ("id", "type", "index", "function")})
                 for i, c in enumerate(message.get("tool_calls") or [])]
        return Reply((message.get("content") or "").strip(), calls, usage.get("prompt_tokens", 0),
                     usage.get("completion_tokens", 0), round(time.perf_counter() - start, 3))

    async def _post_flexibly(self, body: dict, optional: dict) -> dict:
        """Some models reject temperature, max_tokens or response_format. None is essential (the prompts
        ask for JSON anyway), so on HTTP 400 drop one at a time, and remember it if that was the cause."""
        dropped: set[str] = set()
        while True:
            try:
                data = await self._post("/chat/completions", {**body, **optional})
            except LLMError as e:
                if "HTTP 400" not in str(e) or not optional:
                    raise
                named = [k for k in optional if k in str(e)]
                culprit = named[0] if named else list(optional)[-1]
                dropped.add(culprit)
                del optional[culprit]
            else:
                self._refused |= dropped
                return data

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        data = await self._post("/embeddings", {"model": model, "input": texts})
        return [row["embedding"] for row in sorted(data["data"], key=lambda r: r["index"])]


class Cassette:
    """Records replies to a JSONL file, or replays them when there is no live model."""

    def __init__(self, path: Path, live: LLM | None = None, speed: float = 0.0):
        self.path, self.live, self.speed = path, live, speed
        self._tape: dict[str, deque[dict]] = defaultdict(deque)
        if live is None:
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._tape[row["key"]].append(row["reply"])
        else:
            path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def waited(self) -> float:
        return getattr(self.live, "waited", 0.0)

    @staticmethod
    def key(messages: list[dict], tools: list[dict] | None, schema: dict | None) -> str:
        # Tool names only: the full schemas come from the MCP library and change between versions.
        names = [t["function"]["name"] for t in tools or []]
        blob = json.dumps([messages, names, bool(schema)], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    async def chat(self, messages, *, model, tools=None, schema=None) -> Reply:
        key = self.key(messages, tools, schema)
        if self.live is not None:
            reply = await self.live.chat(messages, model=model, tools=tools, schema=schema)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "reply": asdict(reply)}, ensure_ascii=False) + "\n")
            return reply
        if not self._tape[key]:
            raise LLMError("this recording has no reply for that request (did a prompt change?)")
        row = dict(self._tape[key].popleft())
        if self.speed:
            await asyncio.sleep(row["seconds"] / self.speed)
        row["tool_calls"] = [ToolCall(**c) for c in row["tool_calls"]]
        return Reply(**row)
