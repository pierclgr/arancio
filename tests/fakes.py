"""Doubles for the real boundaries: the model provider and the user interface."""

from collections.abc import Generator

from arancio.core.clients.base import Client
from arancio.core.events import LoginNotice
from arancio.core.messages.assistant import AssistantMessage
from arancio.core.messages.base import Message
from arancio.core.requests.base import Request
from arancio.ui.controllers.base import UIController


class ScriptedClient(Client):
    """Client that replays fixed messages instead of calling a provider.

    Attributes:
        histories: the messages the model received, one list for each request.
    """

    _default_model_id = "fake/model"

    def __init__(self, first_reply: list[Message]) -> None:
        """Initialize the client with the first reply of the model.

        Args:
            first_reply: messages of the first reply. Every later reply is plain
                text, which ends the run.
        """
        super().__init__(on_login=lambda notice: None)
        self.histories: list[list[Message]] = []
        self._first_reply: list[Message] = first_reply

    def send_request(self, request: Request) -> Generator[Message, None, None]:
        """Record the request and replay the next reply.

        Args:
            request: the request built by the agent.

        Yields:
            Each message of the reply.
        """
        self.histories.append(list(request.message_list))
        if len(self.histories) == 1:
            yield from self._first_reply
        else:
            yield AssistantMessage(content="more text")


class RecordingController(UIController):
    """User interface that keeps the replayed conversation and refuses questions.

    Attributes:
        conversation: the messages shown by the last conversation reset.
    """

    def __init__(self) -> None:
        """Initialize the controller with an empty conversation."""
        self.conversation: list[Message] = []

    def ask(self, question: str, answers: list[str]) -> str | None:
        """Refuse the question.

        Args:
            question: the text to display.
            answers: the preset answer labels.

        Returns:
            Always None, which means no answer.
        """
        return None

    def cancel_questions(self) -> None:
        """Do nothing, because no question waits for an answer."""

    def show_login(self, login_notice: LoginNotice) -> None:
        """Do nothing, because the fake model needs no login.

        Args:
            login_notice: the login details.
        """

    def reset_conversation(self, messages: list[Message]) -> None:
        """Keep the messages to show.

        Args:
            messages: the replayed conversation.
        """
        self.conversation = messages

    def exit(self) -> None:
        """Do nothing, because there is no window to close."""
