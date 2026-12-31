"""Tests for the permission contracts (PERM-*) in contracts.toml."""

from pathlib import Path

import pytest
from fakes import ScriptedClient

from arancio.core.agents.base import Agent
from arancio.core.events import Decision, PermissionRequest, PermissionResponse
from arancio.core.hooks.manager import HookManager
from arancio.core.messages.tool import ToolCallMessage
from arancio.core.messages.user import UserMessage
from arancio.core.permissions.manager import PermissionManager
from arancio.core.permissions.types import PermissionCategory, PermissionLevel
from arancio.core.tools.manager import ToolManager
from arancio.core.tools.session import ToolSession

Answer = tuple[Decision, str | None]

YES: Answer = (Decision.ALLOW, None)
NO: Answer = (Decision.DENY, None)
NO_WITH_NOTE: Answer = (Decision.DENY, "use another file")


def run_agent(directory: Path, answers: list[Answer]) -> ScriptedClient:
    """Run an agent whose model asks for one shell command per answer.

    Command number N creates the file ``N`` in the directory.

    Args:
        directory: where the commands create their files.
        answers: the user's answer to each tool call, in order.

    Returns:
        The client, with every request the model received.
    """
    tool_calls = [
        ToolCallMessage(
            content="call",
            id=str(index),
            name="ShellCommandTool",
            arguments={"command": f"touch '{directory / str(index)}'"},
        )
        for index in range(len(answers))
    ]
    client = ScriptedClient(first_reply=tool_calls)
    hook_manager = HookManager()
    permissions = {category: PermissionLevel.ASK for category in PermissionCategory}
    agent = Agent(
        client=client,
        permission_manager=PermissionManager(hook_manager, permissions),
        tool_manager=ToolManager(client, hook_manager, ToolSession()),
        hook_manager=hook_manager,
    )

    execution = agent(UserMessage(content="create the files"))
    remaining_answers = iter(answers)
    response = None
    while True:
        try:
            event = execution.send(response)
        except StopIteration:
            return client
        response = None
        if isinstance(event, PermissionRequest):
            decision, note = next(remaining_answers)
            response = PermissionResponse(event.id, decision, note)


@pytest.mark.contract("PERM-1")
@pytest.mark.parametrize("answer", [NO, NO_WITH_NOTE])
def test_denied_tool_is_not_executed(tmp_path: Path, answer: Answer) -> None:
    """A denied command leaves no trace, with or without a note."""
    run_agent(tmp_path, [answer])

    assert not (tmp_path / "0").exists()


@pytest.mark.contract("PERM-2")
def test_queue_continues_after_denial(tmp_path: Path) -> None:
    """A call approved after a denied one still runs."""
    run_agent(tmp_path, [NO, YES])

    assert not (tmp_path / "0").exists()
    assert (tmp_path / "1").exists()


@pytest.mark.contract("PERM-3")
@pytest.mark.parametrize("answers", [[NO], [NO, NO]])
def test_agent_stops_when_all_denied(tmp_path: Path, answers: list[Answer]) -> None:
    """The model is not called again when every call is denied without a note."""
    client = run_agent(tmp_path, answers)

    assert len(client.histories) == 1


@pytest.mark.contract("PERM-4")
@pytest.mark.parametrize("answers", [[NO_WITH_NOTE], [NO_WITH_NOTE, NO]])
def test_agent_reads_denial_note(tmp_path: Path, answers: list[Answer]) -> None:
    """The model is called again and receives the note."""
    client = run_agent(tmp_path, answers)

    assert len(client.histories) == 2
    received = [str(message.content) for message in client.histories[1]]
    assert any("use another file" in content for content in received)


@pytest.mark.contract("PERM-5")
@pytest.mark.parametrize("answers", [[YES, NO], [NO, YES]])
def test_agent_continues_after_approval(tmp_path: Path, answers: list[Answer]) -> None:
    """One approved call is enough to call the model again."""
    client = run_agent(tmp_path, answers)

    assert len(client.histories) == 2
