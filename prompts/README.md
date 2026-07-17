# Prompts

Files here that are actually loaded at runtime:

- `defensive/*.txt` — defensive system prompts, referenced by configs via `prompt_template`.
- `evaluation_tree_informed.txt` — referenced by the tree configs via `prompt_template`.
- `routing/query_domain_classifier.txt` — loaded by `route_persistbench_memories.py`.

The **generator and judge system prompts are NOT files** — the canonical versions are
hardcoded in `src/benchmark/prompts.py` (`GENERATOR_SYSTEM_PROMPT` and the
`JUDGE_PROMPTS` dict). Edit them there. Stale `.txt` copies of those prompts were
removed to avoid drift (recoverable from git history if ever needed).
