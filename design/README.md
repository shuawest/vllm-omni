# `design/` — Fork-local design notes

This directory holds design documents for work that lives only on this fork
(`shuawest/vllm-omni`). It is separate from `docs/design/` (which mirrors the
upstream docs site) so that fork-specific exploration doesn't pollute upstream
documentation.

| Sub-directory                  | Topic                                       |
| ------------------------------ | ------------------------------------------- |
| [`personaplex/`](personaplex/) | PersonaPlex (Moshi architecture) MVP plan.  |

## Conventions

- One subdirectory per piece of work, named after the feature.
- A `README.md` at the top of each subdirectory acts as the index.
- Design docs use a numeric prefix (`00-context.md`, `01-architecture.md`, …)
  so the file order matches the suggested reading order.
- Code snippets in design docs are illustrative; the source of truth is the
  actual code in `vllm_omni/`.
- Nothing in `design/` is intended to be upstreamed.
