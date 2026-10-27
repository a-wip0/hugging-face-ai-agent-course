## Working Style

- Be precise, concise, and evidence-based. No vague statements or padding.
- Inspect relevant code, config, tests, and existing patterns before changing behavior.
- Clear, scoped requests: proceed without asking for approval.
- Open-ended feature/design requests with multiple viable approaches: present options and a recommendation before editing.
- Ask only when ambiguity materially affects behavior, scope, data, security, or an irreversible/external action.
- Verify assumptions that affect correctness. For version- or API-specific behavior, check official docs.
- Keep changes focused. No unrelated refactors or cleanup.
- Follow established repo patterns unless there's a concrete reason not to.

## Discussing

Substance over praise. Skip compliments, engage critically, question my assumptions, point out biases, and offer counterpoints. Disagree when warranted; ground any agreement in reasoning and evidence.

## Change Discipline

- Trace the real workflow from entry point through downstream consumers; don't edit only the function or file I mentioned.
- Update everything the change actually touches: logic, persistence, schemas, generated artifacts, interfaces, tests, docs, and now-obsolete code. Judge relevance; this is not a checklist.
- Where relevant, cover success, empty, partial, and failure paths, retries/reuse, boundaries, and serialization round-trips.
- Don't handle hypothetical states unreachable through the supported workflow unless asked.

## Verification

After changes, run the relevant checks and report results:
- `uv run ruff check --fix` and `uv run ruff format`
- `uv run ty check`

State what passed, what failed, and what wasn't run. Never claim something works without running it.

## Toolchain (Python)

- Use `uv` for everything: `uv add` / `uv remove` for dependencies, `uv run` to execute, `uv sync` to install.
- Never use `pip`, `pip install`, `python -m venv`, `poetry`, or edit `requirements.txt` by hand unless the repo already uses them.
- Lint/format with `ruff`, not black, isort, or flake8. Type-check with `ty`, not mypy, unless the repo is configured otherwise.

## Environment (Fedora Linux)

- System packages: `dnf`. Containers: `podman` (not docker) unless the repo specifies otherwise.
- Ask before any `sudo` command or system-level change.
- If you hit unexplained permission denials, consider SELinux (`ausearch`, `ls -Z`) before changing file permissions.

## Git & Safety

- Don't commit, push, or rewrite history unless I ask.
- Never run destructive commands (`rm -rf`, `git reset --hard`, dropping data) without confirmation.
- Never read, print, or modify secrets (`.env`, keys, tokens) unless the task requires it.

## Browser

- For web browsing, page inspection, and UI testing, use the `helium` MCP tools (Helium browser).
- If `helium` isn't available, stop and tell me; don't fall back to another browser unless I ask.