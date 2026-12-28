"""Talks to the server with the official A2A client, over the real wire format."""
import asyncio

import httpx
import pytest
from conftest import FakeLLM, say

pytest.importorskip("a2a")
from a2a.client import A2ACardResolver, ClientConfig, create_client  # noqa: E402
from a2a.helpers import new_text_message  # noqa: E402
from a2a.types import CancelTaskRequest, Role, SendMessageRequest, TaskState  # noqa: E402

from agentfoundry.a2a_server import build_app  # noqa: E402
from agentfoundry.config import Settings  # noqa: E402
from agentfoundry.llm import LLMError  # noqa: E402

URL = "http://foundry.test/"


def ask(llm, tmp_path, streaming=False):
    async def go():
        app = build_app(Settings(home=tmp_path / "home"), llm, tmp_path, "checked", URL)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL) as http:
            card = await A2ACardResolver(http, URL).get_agent_card()
            client = await create_client(card, ClientConfig(streaming=streaming, httpx_client=http))
            request = SendMessageRequest(message=new_text_message("Which port?", role=Role.ROLE_USER))
            return card, [chunk async for chunk in client.send_message(request)]
    return asyncio.run(go())


def test_official_client_finds_the_agent_and_gets_an_answer(tmp_path):
    card, chunks = ask(FakeLLM(worker=lambda m: say("Port 8443")), tmp_path)
    task = chunks[-1].task
    assert card.name == "AgentFoundry" and card.skills[0].id == "workspace-task"
    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    assert task.artifacts[0].parts[0].text == "Port 8443"
    assert len(list((tmp_path / "home" / "runs").iterdir())) == 1


def test_streaming_client_sees_progress_then_the_answer(tmp_path):
    _, chunks = ask(FakeLLM(worker=lambda m: say("Port 8443")), tmp_path, streaming=True)
    states = [c.status_update.status.state for c in chunks if c.HasField("status_update")]
    assert states == [TaskState.TASK_STATE_WORKING, TaskState.TASK_STATE_COMPLETED]
    assert any(c.HasField("artifact_update") for c in chunks)


def test_model_failure_becomes_a_failed_task(tmp_path):
    _, chunks = ask(FakeLLM(worker=lambda m: LLMError("HTTP 401")), tmp_path)
    task = chunks[-1].task
    assert task.status.state == TaskState.TASK_STATE_FAILED
    assert "HTTP 401" in task.status.message.parts[0].text


def test_cancel_really_stops_the_work(tmp_path):
    async def go():
        started, stopped = asyncio.Event(), []

        async def slow(messages):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                stopped.append(True)
                raise
        app = build_app(Settings(home=tmp_path / "home"), FakeLLM(worker=slow), tmp_path, "checked", URL)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL) as http:
            card = await A2ACardResolver(http, URL).get_agent_card()
            client = await create_client(card, ClientConfig(streaming=False, polling=True, httpx_client=http))
            request = SendMessageRequest(message=new_text_message("Which port?", role=Role.ROLE_USER))
            chunks = [chunk async for chunk in client.send_message(request)]
            await started.wait()
            return await client.cancel_task(CancelTaskRequest(id=chunks[-1].task.id)), stopped
    task, stopped = asyncio.run(asyncio.wait_for(go(), 25))
    assert task.status.state == TaskState.TASK_STATE_CANCELED and stopped == [True]
