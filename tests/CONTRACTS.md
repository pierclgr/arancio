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
