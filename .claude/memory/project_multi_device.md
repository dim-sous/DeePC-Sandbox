---
name: multi-device
description: The computers that hold this repository and what each needs after a pull; git is the only sync between them
metadata:
  type: project
  modified: 2026-12-11
---

The developer works on this repository from a Claude Code cloud session and from VS Code on their
own computer (WSL). Git is the only sync between them. Where the work stands is project-notes'
`deepc/status.md` (`CLAUDE.md`, the table), not these notes.

**On their computer after a pull:** `uv sync` when packages moved; `uv run playwright install
chromium` once. A folder git no longer tracks can stay behind holding only `__pycache__`
(`devkit/sim/`, `devkit/harness/dataset/` and `tools/plants/` after 2026-11-17; `control/`,
`plants/` and `sim/` at the root after the layout move, PR #4): it shadows the real package
(`import plants` finds an empty namespace) and every test fails to import; delete it. Records
saved before a branch that changed a record's fields show as stale in the Lab: run them again.

**Claude Code's own notes** may point here on a computer: `.claude/settings.local.json`
(git-ignored) with `{"autoMemoryDirectory": "<this repository>/.claude/memory"}`.
