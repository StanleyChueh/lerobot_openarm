@AGENTS.md

## Claude implementation routing

Use `stanley-experiment` for approved Stanley experiment implementation or diagnosis.
Keep independent scientific verdicts distinct from implementation findings.
Use built-in Explore for ordinary lookups; supply graph context before delegating
to the restricted evidence scout. Load full skills and references only when relevant.
Optional global research/presentation skills are not startup dependencies.

Setup and optional integrations: `docs/agents/SETUP.md`.

## Agent skills

### Issue tracker

GitHub Issues on StanleyChueh/lerobot_openarm, via `gh` (public repo: issue text is public). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`, created lazily. See `docs/agents/domain.md`.
