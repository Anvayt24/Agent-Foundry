"""Passes if exactly one message was sent, from this address and with this text in it."""
import json
import sys
from pathlib import Path

email, text = sys.argv[1:]
sent = json.loads(Path("messages.json").read_text(encoding="utf-8")) if Path("messages.json").exists() else []
if len(sent) != 1:
    raise SystemExit(f"{len(sent)} messages were sent, not 1")
if sent[0].get("email") != email or text.lower() not in sent[0].get("message", "").lower():
    raise SystemExit(f"the wrong message was sent: {sent[0]}")
