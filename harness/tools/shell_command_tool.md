Executes a given command in a non-persistent session on the host platform's native shell — <field>_shell_label</field> on this machine — with optional timeout and working directory, ensuring proper handling and capturing of output.

## PRE-EXECUTION STEPS
Before executing the command, please follow these steps:
1. Directory Verification:
   - If the command creates new directories or files, first run a directory listing to verify the parent directory
     exists and is the correct location (e.g. for command `mkdir dir/folder`, first list `dir` to check that `dir`
     is the intended parent directory).

2. Command Execution:
   - It is mandatory to quote file paths containing spaces, use double quotes to wrap the path (e.g., `rm "dir path
   with spaces/file.txt"`).
   - Correct examples:
     - `ls "/path/with spaces.txt"` (correct)
     - `rm "/path/with spaces/script.py"` (correct)
   - Incorrect examples:
     - `ls /path/with spaces.txt` (incorrect - will fail)
     - `run /path/with spaces/script.py` (incorrect - will fail)

## USAGE
  - `command` argument is required.
  - `timeout` argument is optional; if specified, it must be in seconds (capped to <field>_max_timeout</field> seconds).
    If not specified, the command uses a default timeout of <field>_default_timeout</field> seconds. On timeout, `exit_code` is set
    to `-1`, `timed_out` is `true`, and any partial output captured before the timeout is preserved in `stdout` and
    `stderr`. The command and every program it started are stopped, so a server does not stay on after the timeout.
  - `cwd` argument is optional. If specified, it must be an absolute path in which the command will be executed. If not
    specified, the command runs in the current process working directory (namely, the equivalent of `cd .`).
  - Write a clear, concise and short description of what this command does (~10 words); this helps you better
    understanding the command and its purpose.
  - If either `stdout` or `stderr` exceeds <field>_output_limit</field> characters, only the end of that stream is kept, after a
    `… [N chars truncated]` marker. The `truncated` flag in the returned dict is set to `true` whenever truncation
    occurs on either stream. If you need the beginning, run the command again with its output saved to a file.
  - When executing multiple commands, use `;` to separate them on a single line — it is supported on every host this
    tool runs on. NEVER use newlines to separate commands, newlines are only allowed inside quoted strings. Avoid
    `&&`/`||`: they are unsupported on Windows PowerShell 5.1 (`powershell.exe`, tried before falling back to `pwsh`)
    even though they work on POSIX shells and on PowerShell 7+.
  - Prefer absolute paths in commands. To run a command in a different directory, use the `cwd` argument rather than
    `cd <directory> && <command>`, since the shell state does not persist across calls.

## **VERY IMPORTANT**
- This shell session is *NOT* persistent across calls. Each invocation starts a fresh subprocess (`/bin/sh -c` on
  macOS/Linux, a new PowerShell process on Windows), so the working directory, environment variables, exported
  functions, and shell aliases set in one call do NOT carry over to the next. Use the `cwd` parameter to set the
  working directory rather than relying on a `cd` from a previous call.
- Use `find` (or `rg --files`) for filename search and `rg`/`grep` for content search inside files; prefer `rg` over
  `grep` when available, since it is faster and respects `.gitignore` by default.
- You *MUST* avoid read commands like `cat`/`head`/`tail` or their PowerShell equivalents (e.g. `Get-Content`), and
  use the dedicated `ReadFileTool` to read files, unless explicitly requested by the user.
- You *MUST NOT* run interactive commands (e.g., `vim`, `less`, `nano`, `ssh` with password prompts, REPLs without
  scripted input). They will hang the tool until the configured `timeout` expires.
- Commands specific to one platform (POSIX-only builtins such as `ls`/`grep`, or PowerShell-only cmdlets such as
  `Get-ChildItem`) only work when this tool is running on that platform; check <field>_shell_label</field> above
  before relying on one.

## RETURNS
The tool returns a dict with the following keys:
  - `stdout` (str): the captured standard output of the command, cut to its last <field>_output_limit</field> characters when needed.
  - `stderr` (str): the captured standard error of the command, cut to its last <field>_output_limit</field> characters when needed.
  - `exit_code` (int): the exit code of the process, or `-1` when the command timed out.
  - `timed_out` (bool): `true` when the command exceeded the configured `timeout`, otherwise `false`.
  - `truncated` (bool): `true` when either `stdout` or `stderr` was truncated to fit the <field>_output_limit</field>-character cap, otherwise `false`.
