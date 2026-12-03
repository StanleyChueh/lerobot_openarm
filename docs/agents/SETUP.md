# Stanley repository agent setup

Launch Claude Code or Codex inside this repository. Shared policy lives in root
`AGENTS.md`; root `CLAUDE.md` imports it with `@AGENTS.md`. Neither file preloads
the research documents or every skill. Original instructions are preserved in
`.claude/references/pre-setup-instructions.md` (not automatically loaded).

## Discovery and routing

| Task | Route |
| --- | --- |
| Approved experiment implementation/diagnosis | Claude `.claude/skills/stanley-experiment/SKILL.md` |
| Independent scientific review/results reproduction | Codex `.agents/skills/stanley-scientific-audit/SKILL.md` |
| Narrow code lookup | Direct graph query when available, then built-in Explore/explorer |
| Graph build/update/navigation | Existing graphify skill; no duplicate entrypoint |
| Literature/novelty evidence or dataset integrity | Relevant audit checks; optional specialist skills if available |
| Presentations | Available presentation tooling; never activate a scientific audit merely for slides |
| Plan interview | Existing `grilling`; use `$grilling` directly in Codex |

Automatic routing is model-driven by skill descriptions, not deterministic dispatch.
Explicit invocation remains available. No skill authorizes training or other expensive
execution. Optional global HF/PPTX skills are not prerequisites and are not installed
by this setup. Ordinary web/source inspection can support research without them.

Built-in exploration is the default. Existing custom scouts remain available:
Codex `stanley_evidence_scout`, Claude `stanley-evidence-scout`. Codex custom agents
inherit parent permissions; a prompt is not a sandbox. For enforced read-only work,
start the parent with `codex --sandbox read-only`. Claude's scout exposes only
Read/Grep/Glob; the parent supplies graph-query context. No skills are preloaded into
scouts and no new agents, model settings or concurrency settings are introduced.

## Source of truth and Notion

Git and immutable artifact hashes establish code and numerical evidence. Treat
handoffs as context, not proof of physical safety or novel contribution. Read only
the records relevant to the task. Use actual Notion MCP calls with
`instructions_version="0.0.6"` where supported:

- [Operating Guide](https://app.notion.com/p/410dd332445d81449a02ec09888f01d6)
- [Research Home](https://app.notion.com/p/410dd332445d814ca434e53a59de1773)
- [Current State](https://app.notion.com/p/410dd332445d8110b489c117225b740b)
- [Experiment Ledger](https://app.notion.com/p/410dd332445d81c1838de858703316ae)
- [Next Experiments](https://app.notion.com/p/410dd332445d81618602fd371f276d4d)
- [Research HQ](https://app.notion.com/p/410dd332445d812c9e2cf80ca3647292)
- [Research handoff skill](https://app.notion.com/p/410dd332445d811591d8f94222fb36fb)

These links grant no access. Each collaborator authenticates their own CLI and
Notion connector and needs workspace authorization. Never copy credentials or
private page bodies into Git. If Notion is unavailable, continue locally where
possible and report the missing synchronization. Update existing records only
within an authorized handoff; preserve original results and verify writes.

## Graphify compatibility

Tested local versions: Codex CLI 0.167.1, Claude Code 2.1.322.
Codex's local `skills/list` discovery found the existing
`.codex/skills/graphify/SKILL.md`; therefore no `.agents/skills/graphify` duplicate
was created. Current documented Codex authoring path for new skills is `.agents/skills`.
If another version cannot discover the legacy path, use the existing file explicitly
and review migration before adding a second skill of the same name.

The existing graphify hooks/settings and skill resources are unchanged. Hooks need
the graphify executable; do not distribute or activate hooks blindly. Graph data is
local and currently covers only sfagen. Check `graphify-out/.graphify_root` before
updates. Do not claim the graph covers other research studies. A missing executable
or graph does not prevent ordinary source inspection or opening the repository.

## Validation and runtime checks

Static checks (Python 3.11+, standard library only):

```bash
python3 scripts/validate_agent_setup.py
git diff --check
```

Optional Claude schema check on supported versions:

```bash
claude plugin validate .claude/agents
```

Fresh-session checks require each user's normal account access. These prompts are
discovery checks, not permission to run experiments:

1. Start `claude` here. Run `/context all` and confirm the imported shared policy.
   Ask: "Which project skill applies to implementing an approved Stanley renderer fix?
   Report its exact path only; do not edit files or run an experiment."
   Then invoke `/stanley-experiment` with the same discovery-only restriction.
2. Start `codex --sandbox read-only` here. Inspect `/skills` and ask:
   "Which project skill applies to independently reproducing Stanley experiment results?
   Report its exact path only; do not run analysis or training."
   Explicit invocation: `$stanley-scientific-audit`.
3. Ask each client about a routine source lookup and a slide request. Neither should
   activate the full research implementation/audit workflow merely for those tasks.

Static validation and native discovery do not demonstrate correct model selection.
Report actual fresh-session observations separately. Personal/managed policy, trust,
disabled skills, tool availability and version differences can affect discovery.
No measured token-saving claim is made.

## Git synchronization

The setup is local until a separately authorized commit and push. Review/stage an
explicit allowlist of instruction files, the two new skills, existing skill resources
needed by collaborators, scout definitions, this document and the validator. Inspect
third-party licenses before redistributing vendored skills. Do not use `git add .`:
the worktree contains unrelated reviews, frozen local artifacts and private runtime data.
Do not include settings/hooks or any credentials without separate review/authorization.

```bash
git add -- AGENTS.md CLAUDE.md .claude/CLAUDE.md \
  .claude/references/pre-setup-instructions.md \
  .agents/skills/stanley-scientific-audit/SKILL.md \
  .claude/skills/stanley-experiment/SKILL.md \
  .codex/agents/stanley-evidence-scout.toml \
  .claude/agents/stanley-evidence-scout.md \
  docs/agents/SETUP.md scripts/validate_agent_setup.py
# Include these existing untracked resources only after reviewing their contents/licenses:
git add -- .codex/skills/graphify .claude/skills/graphify \
  .agents/skills/grill-me .agents/skills/grilling skills-lock.json
git diff -- AGENTS.md
git diff --cached --name-only
git diff --cached --check
```

After commit/push approval, commit only reviewed paths; collaborators then fetch and
check out/merge that configuration commit and restart their sessions. Existing
worktrees on other branches do not automatically acquire the committed changes.
