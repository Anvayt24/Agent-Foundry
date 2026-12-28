"""Settings, read once from the environment (and a .env file if there is one)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI_URL = "https://api.openai.com/v1"
OLLAMA_URL = "http://localhost:11434/v1"


@dataclass(frozen=True)
class Settings:
    base_url: str = OLLAMA_URL
    model: str = "qwen3:4b"
    api_key: str = field(default="", repr=False)
    role_models: dict[str, str] = field(default_factory=dict)
    embed_model: str = ""
    temperature: float = 0.0
    max_output: int = 4096       # tokens one model call may write; stops a runaway reply
    timeout: float = 300.0       # seconds for one model call
    deadline: float = 1800.0     # seconds for one whole run
    max_steps: int = 8           # model calls one agent may make per subtask
    max_tool_result: int = 6000  # characters of one tool result shown to the model
    tool_timeout: float = 120.0  # seconds for one tool call
    max_revisions: int = 1       # times the verifier may send work back
    max_subtasks: int = 6
    workers: int = 3             # peers in the a2a topology
    home: Path = Path(".foundry")

    def model_for(self, role: str) -> str:
        return self.role_models.get(role) or self.model

    @classmethod
    def load(cls) -> Settings:
        load_dotenv(find_dotenv(usecwd=True))

        def env(name: str, default: str = "") -> str:
            return os.environ.get(name) or default  # NAME= with nothing after it counts as not set

        gemini = env("GEMINI_API_KEY") or env("GOOGLE_API_KEY")
        openai = env("OPENAI_API_KEY")
        if env("LLM_BASE_URL"):
            url, key, model = env("LLM_BASE_URL"), env("LLM_API_KEY"), "default"
        elif gemini:
            url, key, model = GEMINI_URL, gemini, env("GEMINI_MODEL", "gemini-3.5-flash-lite")
        elif openai:
            url, key, model = OPENAI_URL, openai, "gpt-6-luna"
        else:
            url, key, model = OLLAMA_URL, "", cls.model
        roles = {r: env(f"{r.upper()}_MODEL") for r in ("planner", "worker", "verifier")}
        return cls(
            base_url=url.rstrip("/"),
            api_key=key,
            model=env("LLM_MODEL", model),
            role_models={r: m for r, m in roles.items() if m},
            embed_model=env("EMBED_MODEL"),
            temperature=float(env("LLM_TEMPERATURE", "0")),
            max_output=int(env("MAX_OUTPUT_TOKENS", str(cls.max_output))),
            timeout=float(env("LLM_TIMEOUT", str(cls.timeout))),
            deadline=float(env("RUN_DEADLINE", str(cls.deadline))),
            max_steps=int(env("MAX_STEPS", str(cls.max_steps))),
            max_tool_result=int(env("MAX_TOOL_RESULT", str(cls.max_tool_result))),
            tool_timeout=float(env("TOOL_TIMEOUT", str(cls.tool_timeout))),
            max_revisions=int(env("MAX_REVISIONS", str(cls.max_revisions))),
            workers=int(env("A2A_WORKERS", str(cls.workers))),
            home=Path(env("FOUNDRY_HOME", ".foundry")),
        )
