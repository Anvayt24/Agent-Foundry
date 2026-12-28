"""Serves AgentFoundry to other agents over the A2A protocol (v1.0, JSON-RPC over HTTP).

Any A2A client can find it through /.well-known/agent-card.json and send it a task.
Needs the extra: pip install -e ".[a2a]"
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from a2a.helpers import new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState
from starlette.applications import Starlette

from . import __version__
from .config import Settings
from .llm import LLM
from .session import open_kit
from .topologies import run
from .trace import Trace


def agent_card(url: str, topology: str) -> AgentCard:
    return AgentCard(
        name="AgentFoundry", version=__version__,
        description=f"Answers questions about one workspace folder, using the {topology} topology.",
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"], default_output_modes=["text/plain"],
        skills=[AgentSkill(id="workspace-task", name="Workspace task", tags=["files", "knowledge"],
                           description="Find, combine and write information in the workspace.",
                           examples=["Which port does the billing service listen on?"])])


class FoundryExecutor(AgentExecutor):
    def __init__(self, settings: Settings, llm: LLM, workspace: Path, topology: str):
        self.settings, self.llm, self.workspace, self.topology = settings, llm, workspace, topology

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not context.current_task:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
        task = TaskUpdater(event_queue, context.task_id, context.context_id)
        await task.start_work()
        request = context.get_user_input()
        name = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{context.task_id[:8]}.jsonl"
        trace = Trace(self.settings.home / "runs" / name, topology=self.topology, request=request)
        async with open_kit(self.settings, self.llm, self.workspace, trace,
                            self.settings.home / "store.db") as kit:
            outcome = await run(self.topology, request, kit)
        if outcome.error:
            await task.failed(new_text_message(outcome.error))
            return
        await task.add_artifact([new_text_part(outcome.answer)], name="answer",
                                metadata={"complete": outcome.complete})
        await task.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).update_status(
            TaskState.TASK_STATE_CANCELED)


def build_app(settings: Settings, llm: LLM, workspace: Path, topology: str, url: str) -> Starlette:
    card = agent_card(url, topology)
    handler = DefaultRequestHandler(FoundryExecutor(settings, llm, workspace, topology),
                                    InMemoryTaskStore(), card)
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])
