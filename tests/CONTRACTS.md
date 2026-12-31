# Contracts

Behaviors that must never break. The user approves this file; every test
names the contract it protects. At most 3 tests for each contract.

## Permissions

- **PERM-1**: a denied tool is never executed.
- **PERM-2**: after a denial, the other queued tool calls are still handled.
- **PERM-3**: when every tool call is denied without a note, the agent stops
  and generates no more text.
- **PERM-4**: when a denial has a note, the agent continues, so the model can
  read the note and answer it.
- **PERM-5**: when at least one tool call is approved, the agent continues.

## Files

They apply both to an edit and to an overwrite.

- **FILE-1**: an existing file that the agent never read is not changed, and
  the error tells the agent to read it first.
- **FILE-2**: a file that changed on disk after the last read is not changed,
  and the error tells the agent to read it again.

## Sessions

They apply when a conversation is closed and then resumed.

- **SESS-1**: every finished message and tool result comes back, in the same
  order.
- **SESS-2**: the model, the permissions and the working directory of the
  session come back.
- **SESS-3**: a reply that was not finished does not come back.
- **SESS-4**: a tool that was not finished does not run again, and the agent
  knows that its outcome is unknown.
- **SESS-5**: a file that the agent read counts as read only if it did not
  change in the meantime.

## Shell commands

- **SHELL-1**: when a command runs out of time, it is stopped together with
  every program it started.
- **SHELL-2**: when a command fails, the agent receives its output, its error
  text and its exit code, in a result marked as an error.
- **SHELL-3**: when an output is too long, the agent receives its final part
  and knows how much text was cut.
