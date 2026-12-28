"""One extra tool: run code. It runs on this computer with no sandbox, so use a model you trust."""
import subprocess
import sys


def run_python(code: str) -> str:
    """Run Python code from the project's top folder and return what it prints.
    For example: from shop.text import slugify; print(slugify("A b"))"""
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return "Stopped after 20 seconds."
    return (done.stdout + done.stderr).strip() or "It ran and printed nothing."
