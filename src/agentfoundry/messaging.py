"""The in-process message bus that peers use in the a2a topology.

This is agents talking inside one program. For the A2A network protocol, see a2a_server.py.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .trace import Trace


class Kind(StrEnum):
    TASK = "task"          # planner to worker
    RESULT = "result"      # worker to verifier
    REVISE = "revise"      # verifier back to the same worker
    VERIFIED = "verified"  # verifier to planner


@dataclass(frozen=True)
class Message:
    sender: str
    recipient: str
    kind: Kind
    payload: Any
    task_id: str
    attempt: int = 0


class MessageBus:
    def __init__(self, trace: Trace):
        self._inboxes: dict[str, asyncio.Queue[Message]] = {}
        self._trace = trace

    def register(self, name: str) -> None:
        self._inboxes[name] = asyncio.Queue()

    def send(self, msg: Message) -> None:
        if msg.recipient not in self._inboxes:
            raise ValueError(f"nobody called {msg.recipient!r} is on the bus")
        self._trace.add("message", msg.sender, to=msg.recipient, type=msg.kind.value,
                        task_id=msg.task_id, attempt=msg.attempt)
        self._inboxes[msg.recipient].put_nowait(msg)

    async def receive(self, name: str) -> Message:
        return await self._inboxes[name].get()
