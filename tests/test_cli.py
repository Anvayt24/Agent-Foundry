"""Runs the real command as a user would, in a clean folder with no model available."""
import json
import os
import subprocess
import sys

import pytest


@pytest.fixture
def foundry(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_MODEL")) and not k.startswith("LLM_")}
    env |= {"LLM_BASE_URL": "http://127.0.0.1:9/v1", "PYTHONUTF8": "1"}

    def call(*args):
        return subprocess.run([sys.executable, "-m", "agentfoundry", *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
    return call


@pytest.mark.parametrize("args,message", [
    (["doctor"], "See .env.example"), (["try"], "foundry: cannot reach"), (["bench"], "it continues"),
    (["probe"], "foundry: cannot reach"), (["bench", "nowhere"], "no tasks.toml in nowhere"),
    (["try", "--task", "nope"], "no task called nope"),
    (["bench", "-t", "single,nope"], "unknown topology: nope"), (["ingest", "nowhere"], "no such file"),
    (["report", "nowhere"], "foundry:"), (["doctor", "bad"], "'broken' did not start")])
def test_failures_are_one_line_not_a_traceback(foundry, tmp_path, args, message):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad/tasks.toml").write_text('[[task]]\nid = "a"\nkind = "k"\nprompt = "p"\ncontains = ["x"]')
    (tmp_path / "bad/mcp.json").write_text(json.dumps({"mcpServers": {"broken": {"command": "no-such-program"}}}))
    done = foundry(*args)
    assert done.returncode == 1
    assert message in done.stdout + done.stderr and "Traceback" not in done.stderr


def test_ingest_reports_what_it_indexed(foundry, tmp_path):
    (tmp_path / "a.md").write_text("hello", encoding="utf-8")
    assert "Indexed 1 files as 1 passages" in foundry("ingest", "a.md").stdout


def test_demo_replays_the_recorded_model_without_a_key(foundry, tmp_path):
    done = foundry("demo", "--no-open", "--speed", "1000", "--task", "incident-lead")
    assert done.returncode == 0, done.stderr
    lines = [line.split()[:2] for line in done.stdout.splitlines() if "incident-lead" in line]
    assert lines == [["pass", "single"], ["FAIL", "checked"], ["FAIL", "pipeline"], ["FAIL", "a2a"]]
    assert "reply" not in done.stdout and (tmp_path / ".foundry/demo/report.html").exists()
