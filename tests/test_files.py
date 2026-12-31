"""Tests for the file contracts (FILE-*) in contracts.toml."""

import os
from pathlib import Path

import pytest

from arancio.core.hooks.manager import HookManager
from arancio.core.messages.tool import (
    ToolCallMessage,
    ToolErrorMessage,
    ToolResultMessage,
)
from arancio.core.tools.base import Tool
from arancio.core.tools.files.edit import EditFileTool
from arancio.core.tools.files.read import ReadFileTool
from arancio.core.tools.files.write import WriteFileTool
from arancio.core.tools.session import ToolSession

CHANGES: list[tuple[type[Tool], dict[str, str]]] = [
    (EditFileTool, {"old_string": "original", "new_string": "agent"}),
    (WriteFileTool, {"content": "agent text"}),
]


def call_tool(
    tool_class: type[Tool], session: ToolSession, path: Path, **arguments: str
) -> ToolResultMessage:
    """Call a file tool like the agent does.

    Args:
        tool_class: the tool to call.
        session: the record of the files read so far.
        path: the file to work on.
        **arguments: the other arguments of the tool.

    Returns:
        The result that the model receives.
    """
    tool_call = ToolCallMessage(
        content="call",
        id="0",
        name=tool_class.__name__,
        arguments={"file_path": str(path), **arguments},
    )
    result, _ = tool_class(HookManager(), session).call(tool_call)
    return result


@pytest.mark.contract("FILE-1")
@pytest.mark.parametrize(("tool_class", "arguments"), CHANGES)
def test_unread_file_is_not_changed(
    tmp_path: Path, tool_class: type[Tool], arguments: dict[str, str]
) -> None:
    """A change to an unread file fails and asks to read it first."""
    path = tmp_path / "file.txt"
    path.write_text("original text")

    result = call_tool(tool_class, ToolSession(), path, **arguments)

    assert path.read_text() == "original text"
    assert isinstance(result, ToolErrorMessage)
    assert "read it first" in str(result.content)


@pytest.mark.contract("FILE-2")
@pytest.mark.parametrize(("tool_class", "arguments"), CHANGES)
def test_file_changed_after_read_is_not_changed(
    tmp_path: Path, tool_class: type[Tool], arguments: dict[str, str]
) -> None:
    """A change based on an old read fails and asks to read again."""
    path = tmp_path / "file.txt"
    path.write_text("original text")
    session = ToolSession()
    call_tool(ReadFileTool, session, path)
    read_time = path.stat().st_mtime

    path.write_text("original text, changed by the user")
    # move the time forward, so the test does not depend on the disk clock
    os.utime(path, (read_time + 1, read_time + 1))
    result = call_tool(tool_class, session, path, **arguments)

    assert path.read_text() == "original text, changed by the user"
    assert isinstance(result, ToolErrorMessage)
    assert "re-read" in str(result.content)
