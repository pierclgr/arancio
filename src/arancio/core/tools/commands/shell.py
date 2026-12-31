"""Shell command tool exposing a cross-platform command runner to LLM clients."""

import contextlib
import os
import platform
import shutil
import signal
import subprocess
from typing import Annotated, Type

from pydantic import Field

from arancio.core.parsers.tool_results.commands.shell import (
    ShellCommandToolResultParser,
)
from arancio.core.tools.base import Tool
from arancio.core.tools.commands.constants import (
    SHELL_DEFAULT_TIMEOUT,
    SHELL_MAX_TIMEOUT,
    SHELL_OUTPUT_LIMIT,
)


class ShellCommandTool(Tool):
    """Run a shell command via the host platform's native shell.

    Dispatches to ``/bin/sh -c`` on macOS/Linux, or to PowerShell on Windows. Captures
    ``stdout`` and ``stderr`` separately, returns the process exit code and reports
    whether the run timed out or produced truncated output.
    """

    _default_timeout: int = SHELL_DEFAULT_TIMEOUT
    _max_timeout: int = SHELL_MAX_TIMEOUT
    _output_limit: int = SHELL_OUTPUT_LIMIT
    _result_parser: Type[ShellCommandToolResultParser] = ShellCommandToolResultParser

    @property
    def _is_windows(self) -> bool:
        """Report whether the tool is running on Windows.

        Returns:
            ``True`` when the host OS is Windows, ``False`` otherwise.
        """
        return platform.system() == "Windows"

    @property
    def _shell_label(self) -> str:
        """A human-readable label for the shell in effect on this host.

        Returns:
            ``"PowerShell"`` on Windows, or the POSIX shell description
            otherwise.
        """
        return "PowerShell" if self._is_windows else "POSIX shell (`/bin/sh -c`)"

    def _execute(
        self,
        command: str,
        timeout: Annotated[int, Field(ge=1, le=SHELL_MAX_TIMEOUT)] | None = None,
        cwd: str | None = None,
    ) -> dict:
        """Run a command through the host platform's native shell.

        Args:
            command: the command to run via the host platform's native shell
                (POSIX /bin/sh on macOS/Linux, PowerShell on Windows).
            timeout: maximum runtime in seconds. Defaults to 120, capped at 600.
            cwd: absolute working directory for the command. Defaults to the
                current process working directory ("./").

        Returns:
            A dict with keys ``stdout`` (str), ``stderr`` (str),
            ``exit_code`` (int), ``timed_out`` (bool) and ``truncated``
            (bool). On timeout ``exit_code`` is ``-1`` and any partial
            output captured before the timeout is included. A timeout also
            stops every program started by the command.
        """
        effective_timeout = max(
            1, min(timeout or self._default_timeout, self._max_timeout)
        )

        shell_command: str | list[str] = command
        if self._is_windows:
            shell_command = [
                self._resolve_powershell_host(),
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ]

        # the new session puts the command and its programs in one process group,
        # so they can be stopped together
        with subprocess.Popen(
            shell_command,
            shell=not self._is_windows,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=effective_timeout)
                exit_code = process.returncode
                timed_out = False
            except subprocess.TimeoutExpired as exc:
                self._stop(process)
                if self._is_windows:
                    # on Windows the exception does not hold the partial output
                    stdout, stderr = process.communicate()
                else:
                    stdout = self._decode(exc.stdout)
                    stderr = self._decode(exc.stderr)
                exit_code = -1
                timed_out = True
            except BaseException:
                self._stop(process)
                raise

        stdout, stdout_truncated = self._truncate(stdout)
        stderr, stderr_truncated = self._truncate(stderr)

        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "truncated": stdout_truncated or stderr_truncated,
        }

    def _stop(self, process: subprocess.Popen[str]) -> None:
        """Stop a command together with every program it started.

        Args:
            process: the running shell process of the command.
        """
        if self._is_windows:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
            )
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)

    @staticmethod
    def _resolve_powershell_host() -> str:
        """Return the first available PowerShell executable.

        Returns:
            The path or executable name for the selected PowerShell host.

        Raises:
            RuntimeError: when neither ``powershell.exe`` nor ``pwsh`` is found.
        """
        for name in ("powershell.exe", "pwsh"):
            host = shutil.which(name)
            if host:
                return host
        raise RuntimeError("PowerShell host not found: powershell.exe or pwsh")

    @staticmethod
    def _decode(stream: bytes | str | None) -> str:
        """Normalize a captured stream to a string.

        Args:
            stream: the raw stream contents, possibly ``None`` or bytes
                when raised from a ``TimeoutExpired`` exception.

        Returns:
            The stream decoded as UTF-8 with replacement on errors, or
            an empty string when ``stream`` is ``None``.
        """
        if stream is None:
            return ""
        if isinstance(stream, bytes):
            return stream.decode(errors="replace")
        return stream

    @classmethod
    def _truncate(cls, output: str) -> tuple[str, bool]:
        """Keep the end of a long stream, after a truncation marker.

        Errors and summaries are usually at the end of an output.

        Args:
            output: the captured stream contents.

        Returns:
            A tuple of the (possibly truncated) string and a flag
            indicating whether truncation occurred.
        """
        if len(output) <= cls._output_limit:
            return output, False
        dropped = len(output) - cls._output_limit
        return (
            f"… [{dropped} chars truncated]\n" + output[-cls._output_limit :],
            True,
        )
