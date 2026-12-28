import pytest

from agentfoundry import mcp_server
from agentfoundry.mcp_server import ToolError, file_search, inside


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    for name in ("Sales/North.csv", "Sales/deep/old.csv", "notes.md", "node_modules/x/lib.csv", ".git/config"):
        path = tmp_path / "ws" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    (tmp_path / "outside.csv").write_text("secret", encoding="utf-8")
    monkeypatch.setattr(mcp_server, "ROOT", (tmp_path / "ws").resolve())
    return tmp_path


@pytest.mark.parametrize("pattern,found", [
    ("*", "Sales/North.csv\nSales/deep/old.csv\nnotes.md"), ("*.CSV", "Sales/North.csv\nSales/deep/old.csv"),
    ("**/*.csv", "Sales/North.csv\nSales/deep/old.csv"), ("sales/n*", "Sales/North.csv"),
    ("sales\\n*", "Sales/North.csv"), ("north notes", "Sales/North.csv\nnotes.md")])
def test_file_search_is_the_same_on_every_system_and_skips_junk(pattern, found):
    assert file_search(pattern) == found


@pytest.mark.parametrize("pattern", ["../*", "/etc/*", "..", "a/../../*"])
def test_patterns_cannot_leave(pattern):
    with pytest.raises(ToolError):
        file_search(pattern)


def test_links_out_of_the_workspace_are_refused(workspace):
    link = workspace / "ws" / "link.csv"
    try:
        link.symlink_to(workspace / "outside.csv")
    except OSError:
        pytest.skip("this system does not allow creating links")
    assert "link.csv" not in file_search("*.csv")
    with pytest.raises(ToolError, match="outside"):
        inside("link.csv")
