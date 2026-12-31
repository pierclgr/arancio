"""Doubles for the real boundaries: the model provider."""

from collections.abc import Generator

from arancio.core.clients.base import Client
from arancio.core.messages.assistant import AssistantMessage
from arancio.core.messages.base import Message
from arancio.core.requests.base import Request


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
