# Changelog

## Unreleased

### Fixed
- Deadline evidence no longer accepts `hábil`, `naturaleza`, `naturalización` or `recursos naturales` as a period term (6-letter prefix collisions `habil`/`natura`); `10 días hábiles/naturales` and `<number> hábiles/naturales` still match. Eval outputs unchanged.

### Added
- Optional OpenAI-compatible model adapter (standard library only) and demo options `--model-url` / `--model`, for local servers such as Ollama. The citation validator is unchanged; no model quality figure has been measured.
- `sovereign-rag-eval --json`: versioned (schema 1) per-question diagnostics with dataset identity (file name, SHA-256), retrieved documents, abstention reason, citation counts and failure reasons. The default text report and its denominators are unchanged.

## 0.1.0

Changes since v0.0.1 (2 commits on main; see `git log v0.0.1..v0.1.0`).

### Fixed
- The pipeline now abstains when the question asks for an attribute (for example pay) and no retrieved passage carries a matching marker, instead of returning a cited answer that does not address it. New tests cover this; design notes in ADR 0005.

### Changed
- CI actions moved to current major versions.

### Known limits
- Requested-attribute checks are finite lexical guards, not entailment. Prefix collisions remain (the pay marker `comple` matches both `complemento` and `completa`), so a count-only statement can still pass a pay-marker check.
- Tiny corpus (11 BOE documents), lexical retrieval only, extractive answers, no LLM. See the README.
