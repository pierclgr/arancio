"""Tests for the shell command contracts (SHELL-*) in contracts.toml."""

import os
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from arancio.core.hooks.manager import HookManager
from arancio.core.messages.tool import (
    ToolCallMessage,
    ToolErrorMessage,
    ToolResultMessage,
)
from arancio.core.tools.commands.constants import SHELL_OUTPUT_LIMIT
from arancio.core.tools.commands.shell import ShellCommandTool
from arancio.core.tools.session import ToolSession

STOP_DEADLINE: float = 2.0
# far below the 30 seconds that the programs last
MAX_CALL_TIME: float = 10.0


def run_command(command: str, **arguments: Any) -> ToolResultMessage:
    """Run a shell command like the agent does.

    Args:
        command: the command to run.
        **arguments: the other arguments of the tool.

    Returns:
        The result that the model receives.
    """
    tool_call = ToolCallMessage(
        content="call",
        id="0",
        name="ShellCommandTool",
        arguments={"command": command, **arguments},
    )
    result, _ = ShellCommandTool(HookManager(), ToolSession()).call(tool_call)
    return result


def is_running(process_id: int) -> bool:
    """Tell whether a process is still running shortly after a stop.

    Args:
        process_id: the process to look for.

    Returns:
        False as soon as the process is gone, True if it is there at the deadline.
    """
    deadline = time.monotonic() + STOP_DEADLINE
    while time.monotonic() < deadline:
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.contract("SHELL-1")
@pytest.mark.parametrize(
    "command",
    [
        # the shell waits for the program
        "sh -c 'echo $$ > id.txt; exec sleep 30'; true",
        # the program runs in the background
        "sleep 30 & echo $! > id.txt; wait",
    ],
)
def test_timeout_stops_started_programs(tmp_path: Path, command: str) -> None:
    """The program started by the command is gone after the timeout."""
    start = time.monotonic()
    run_command(command, timeout=1, cwd=str(tmp_path))
    call_time = time.monotonic() - start

    # each command saves the process id of the program that it starts
    process_id = int((tmp_path / "id.txt").read_text())
    still_running = is_running(process_id)
    if still_running:
        os.kill(process_id, signal.SIGKILL)
    assert not still_running
    # the program was stopped, it did not end alone
    assert call_time < MAX_CALL_TIME


@pytest.mark.contract("SHELL-2")
def test_failed_command_is_reported() -> None:
    """The model reads what the command wrote and how it ended."""
    result = run_command("echo some output; echo the reason >&2; exit 42")

    assert isinstance(result, ToolErrorMessage)
    for expected in ("some output", "the reason", "42"):
        # the command text is not part of the result, so this is its real outcome
        assert expected in str(result.content)


@pytest.mark.contract("SHELL-3")
@pytest.mark.parametrize("stream", [1, 2])
def test_long_output_keeps_the_end(stream: int) -> None:
    """The model reads the last characters of each stream and the size of the cut."""
    letters = SHELL_OUTPUT_LIMIT + 1000
    result = run_command(
        f"{{ printf START; head -c {letters} /dev/zero | tr '\\0' x; printf END; }}"
        f" >&{stream}"
    )

    content = str(result.content)
    kept_letters = SHELL_OUTPUT_LIMIT - len("END")
    cut = len("START") + letters - kept_letters
    assert "x" * kept_letters + "END" in content
    assert "x" * (kept_letters + 1) not in content
    assert "START" not in content
    assert f"[{cut} chars truncated]" in content
