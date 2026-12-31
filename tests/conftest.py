"""Pytest setup: keep every test off the user's real arancio directory."""

from pathlib import Path

import pytest

from arancio.core.builders import system_prompt as system_prompt_builder
from arancio.core.tools import base as tools_base

_REPO_HARNESS: Path = Path(__file__).resolve().parent.parent / "harness"


@pytest.fixture(autouse=True)
def _use_repo_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the harness files from the repository instead of the real home."""
    monkeypatch.setattr(tools_base, "TOOLS_HARNESS_PATH", _REPO_HARNESS / "tools")
    monkeypatch.setattr(
        system_prompt_builder,
        "SYSTEM_PROMPT_HARNESS_PATH",
        _REPO_HARNESS / "system_prompt.md",
    )
