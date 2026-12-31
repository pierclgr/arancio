"""Tests for the session contracts (SESS-*) in contracts.toml."""

import os
from pathlib import Path
from typing import Any

import pytest
from fakes import RecordingController, ScriptedClient

from arancio.application import base as application_base
from arancio.application.base import Application
from arancio.core.messages.assistant import AssistantChunkMessage, AssistantMessage
from arancio.core.messages.base import Message
from arancio.core.messages.tool import ToolCallMessage
from arancio.core.messages.user import UserMessage
from arancio.core.permissions.types import PermissionCategory, PermissionLevel
from arancio.core.plugins import manager as plugin_manager
from arancio.core.tools.commands.shell import ShellCommandTool
from arancio.storage import manager as storage_manager

SESSION_NAME: str = "work"
MODEL: dict[str, Any] = {
    "provider": "openai",
    "name": "first",
    "reasoning": {"effort": "low"},
}
OTHER_MODEL: dict[str, Any] = {
    "provider": "anthropic",
    "name": "second",
    "reasoning": {"effort": "high"},
}


class OpenApp:
    """One launch of arancio, with a scripted model and no real window.

    Attributes:
        application: the real application.
        client: the scripted model.
        controller: the recording user interface.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, first_reply: list[Message]
    ) -> None:
        """Launch the application with every tool allowed.

        Args:
            monkeypatch: the fixture that replaces the model provider.
            first_reply: messages of the first reply of the model.
        """
        self.client = ScriptedClient(first_reply)
        self.controller = RecordingController()
        # the application builds the main client with stream=True
        monkeypatch.setattr(
            application_base,
            "LiteLLMClient",
            lambda on_login, stream: self.client if stream else ScriptedClient([]),
        )
        self.application = Application.build(self.controller)
        self.application.update_settings(
            model=MODEL,
            permissions={
                category: PermissionLevel.AUTO
                for category in (PermissionCategory.WRITE, PermissionCategory.EXECUTE)
            },
        )


@pytest.fixture(autouse=True)
def _use_temporary_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep settings, sessions and the working directory in a temporary folder."""
    monkeypatch.setattr(storage_manager, "ARANCIO_DEFAULT_DIR", tmp_path / "home")
    monkeypatch.setattr(plugin_manager, "PLUGIN_DISCOVERY_DIRECTORIES", ())
    monkeypatch.chdir(tmp_path)


def tool_call(name: str, call_id: str = "0", **arguments: str) -> ToolCallMessage:
    """Build a tool call of the model.

    Args:
        name: the tool to call.
        call_id: the identifier of the call.
        **arguments: the arguments of the tool.

    Returns:
        The tool call.
    """
    return ToolCallMessage(content="call", id=call_id, name=name, arguments=arguments)


@pytest.mark.contract("SESS-1")
def test_finished_messages_come_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """The user and the model find the same conversation as before."""
    first = OpenApp(
        monkeypatch,
        [
            AssistantMessage(content="I run it"),
            tool_call("ShellCommandTool", command="echo done"),
        ],
    )
    first.application.rename(SESSION_NAME)
    shown = list(first.application.submit("run the command"))
    first.application.shutdown()

    second = OpenApp(monkeypatch, [AssistantMessage(content="hello again")])
    second.application.resume(SESSION_NAME)
    list(second.application.submit("continue"))

    # text, tool call, tool result and final text
    assert len(shown) == 4
    expected = [UserMessage(content="run the command"), *shown]
    assert second.controller.conversation == expected
    assert second.client.histories[0][:-1] == expected


@pytest.mark.contract("SESS-2")
def test_session_settings_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session values win over the ones used after it."""
    first_directory = tmp_path / "first"
    first_directory.mkdir()
    first = OpenApp(monkeypatch, [AssistantMessage(content="hello")])
    first.application.rename(SESSION_NAME)
    first.application.change_directory(first_directory)
    list(first.application.submit("hello"))
    status = first.application.status()
    permissions = first.application.permission_levels()
    model_id = first.client.model_id
    first.application.shutdown()

    os.chdir(tmp_path)
    second = OpenApp(monkeypatch, [])
    second.application.update_settings(
        model=OTHER_MODEL,
        permissions={PermissionCategory.EXECUTE: PermissionLevel.NONE},
    )
    assert second.application.status().model != status.model
    assert second.application.permission_levels() != permissions
    second.application.resume(SESSION_NAME)

    assert second.application.status() == status
    assert second.application.permission_levels() == permissions
    assert second.client.model_id == model_id
    assert second.client.reasoning.effort == "low"
    assert Path.cwd() == first_directory


@pytest.mark.contract("SESS-3")
def test_unfinished_reply_does_not_come_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the user message remains when the reply was cut."""
    first = OpenApp(
        monkeypatch,
        [
            AssistantChunkMessage(content="one "),
            AssistantChunkMessage(content="two "),
            AssistantMessage(content="one two three"),
        ],
    )
    first.application.rename(SESSION_NAME)
    execution = first.application.submit("write a text")
    # a message is saved when the next one is requested, so read two chunks
    assert next(execution) == AssistantChunkMessage(content="one ")
    assert next(execution) == AssistantChunkMessage(content="two ")
    execution.close()
    first.application.shutdown()

    second = OpenApp(monkeypatch, [AssistantMessage(content="hello again")])
    second.application.resume(SESSION_NAME)
    list(second.application.submit("continue"))

    expected = [UserMessage(content="write a text")]
    assert second.controller.conversation == expected
    assert second.client.histories[0][:-1] == expected


@pytest.mark.contract("SESS-4")
def test_unfinished_tool_does_not_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command ran once and the model reads that its outcome is unknown."""
    log = tmp_path / "log.txt"
    first = OpenApp(
        monkeypatch, [tool_call("ShellCommandTool", command=f"echo run >> '{log}'")]
    )
    first.application.rename(SESSION_NAME)
    real_execute = ShellCommandTool._execute

    def run_then_stop(*args: Any, **kwargs: Any) -> None:
        """Run the command, then stop arancio before the result is saved.

        Args:
            *args: the arguments of the real function.
            **kwargs: the options of the real function.

        Raises:
            KeyboardInterrupt: always, after the command.
        """
        real_execute(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ShellCommandTool, "_execute", run_then_stop)
        with pytest.raises(KeyboardInterrupt):
            list(first.application.submit("run the command"))
    first.application.shutdown()

    second = OpenApp(monkeypatch, [AssistantMessage(content="hello again")])
    second.application.resume(SESSION_NAME)
    list(second.application.submit("continue"))

    assert log.read_text() == "run\n"
    _, call, result, _ = second.client.histories[0]
    assert (call.role, call.id) == ("tool_call", "0")
    assert result.id == "0"
    assert "may or may not have completed" in str(result.content)


@pytest.mark.contract("SESS-5")
def test_read_file_counts_only_if_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a resume the agent can overwrite only the file that did not change."""
    same, changed = tmp_path / "same.txt", tmp_path / "changed.txt"
    same.write_text("original")
    changed.write_text("original")
    first = OpenApp(monkeypatch, [AssistantMessage(content="read")])
    first.application.rename(SESSION_NAME)
    list(first.application.submit(f"read @{same} and @{changed}"))
    first.application.shutdown()

    read_time = changed.stat().st_mtime
    changed.write_text("changed by the user")
    # move the time forward, so the test does not depend on the disk clock
    os.utime(changed, (read_time + 1, read_time + 1))
    second = OpenApp(
        monkeypatch,
        [
            tool_call("WriteFileTool", "0", file_path=str(same), content="agent"),
            tool_call("WriteFileTool", "1", file_path=str(changed), content="agent"),
        ],
    )
    second.application.resume(SESSION_NAME)
    list(second.application.submit("overwrite both"))

    assert same.read_text() == "agent"
    assert changed.read_text() == "changed by the user"
