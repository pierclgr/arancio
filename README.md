<h2 align="center">ARANCIO</h2>

<p align="center"><em>Just another coding agent, written in Python</em></p>

<p align="center">
  <a href="https://www.repostatus.org/#wip"><img src="https://flat.badgen.net/badge/repo%20status/WIP/orange" alt="Project Status: WIP – Initial development is in progress, but there has not yet been a stable, usable release suitable for the public."></a>
</p>

Arancio ("another coding agent") is a terminal-based coding assistant. It provides a Textual TUI and runs a multi-turn agent loop against LLM providers through LiteLLM's Responses API. The provider is selected by model identifier, so the same interface can work with providers supported by LiteLLM.

The agent can inspect and modify files, run shell commands, and search or fetch web pages. Each tool category is controlled by a permission level, allowing actions to run automatically, require confirmation, or remain unavailable. Conversations are persisted locally and can be resumed in later sessions.

## Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/)
- Credentials for the LLM provider and model you intend to use

## Getting Started

Install the project dependencies and launch the TUI:

```sh
uv sync
uv run arancio
```

Configure provider credentials as required by LiteLLM before sending a prompt. Arancio stores its local configuration, harness files, and session history under `~/.arancio/`.

## Features

- Provider-agnostic LLM access through LiteLLM and the Responses API
- Streaming responses and multi-turn tool-use loops
- File read, write, and edit tools protected by read-first and change-detection checks
- Shell, web search, and web fetch tools
- Configurable read, write, web, and command-execution permissions
- Persistent sessions, including conversation history and resumable work
- Built-in slash commands for changing models, permissions, effort, and sessions

## File Attachments

Mention a file in a prompt to attach its contents:

- `@file.py` reads from the beginning.
- `@file.py:110` reads line 110.
- `@file.py:110-120` reads lines 110 through 120, inclusive.
- `@"folder/file name.py":110-120` supports paths containing spaces.
- `@file.md:raw` reads Markdown without expanding dynamic tags.
- `@file.md:110-120:raw` selects raw Markdown source lines.

Zero, negative and reversed selectors, and selectors starting beyond the end
of the file, fall back to the whole-file read when the file exists. A range
that starts within the file and ends beyond it returns through the last line.
Every read selects at most 2,000 raw source lines. A valid range in a longer
file can start beyond line 2,000.

For Markdown, source lines are selected and capped before dynamic Markdown
expansion. Only complete tags in the selected text expand; cut-off tags remain
literal. Expanded output can exceed 2,000 lines. Its numbering starts at `1`,
and the footer separately shows the original source range. Model-initiated
file reads use the same source-selection and expansion order.

The `:raw` modifier applies only to `.md` files and also works with quoted
paths. Raw reads keep source line numbers and leave dynamic tags untouched.
Model-initiated reads can request this with `raw_markdown=true`; the default
is `false`, which expands dynamic Markdown tags.

## External Plugins

Arancio imports Python modules under `~/.arancio/plugins/` and its subfolders.
For example, `weather/forecast.py` loads as `arancio_plugins.weather.forecast`.
Folders can omit `__init__.py`. Discovery skips hidden and underscore-prefixed
directories and supports standalone `.pyc` files built for the Python version
running Arancio.

Each module runs its top-level code when imported, including helpers. A class
decorated with `@plugin()` registers under its class name or its `name=` override.
To enable it, use that plugin name in the `plugins` section of `settings.yml`.

## Project Structure

```text
src/arancio/
  application/  Backend operations, lifecycle, status, and startup
  core/         Agent loop, messages, clients, tools, permissions, and parsers
  ui/           Frontend controller contract, Textual adapter, and widgets
  commands/     Input adapters for Application operations
  prompt/       Prompt parsing and user-action execution
  sessions/     Session facade, detached state, recording, validation, and replay
  settings/     Settings snapshots, validation and persistence through Storage
  storage/      Generic filesystem operations under the application data root
harness/        Source system prompt and tool descriptions/schemas
tests/          Unit and integration tests
hooks/          Git hooks for linting, formatting, docstrings, and tests
```

At runtime, the tool harness and system prompt are loaded from `~/.arancio/harness/`. The repository's `harness/` directory is the source copy used by tests and for populating that runtime location.

The backend architecture refactor is implemented through Application. Textual and
the existing UI entry point still await frontend integration with that API.

## Development

Run the test suite and linter with:

```sh
uv run pytest tests/
uv run ruff check src/ tests/
```

Format the code with:

```sh
uv run ruff format src/ tests/
```

The checked-in Git hooks run formatting and linting before commits, and docstring checks plus the full test suite before pushes.

## License

This repository does not currently declare a license.
