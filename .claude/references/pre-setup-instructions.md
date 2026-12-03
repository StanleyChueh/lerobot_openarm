# Preserved instructions before Stanley setup

Not an active instruction entrypoint.

## AGENTS.md

```text
# Agent notes (Codex / Claude)

**Start here for the simulation-free data augmentation work (OpenArm, Nov 2026):**
`research/sim_free_augmentation/sfagen/HANDOFF.md`

It describes:
- the single pipeline (`sfagen`) that generates the four published Hugging Face datasets;
- the method (`PIPELINE.md`) and the novelty check (`NOVELTY.md`);
- results, strengths, weaknesses and next steps.

**Rules:**
- **Frozen code.** Do not modify the frozen studies under `research/sim_free_augmentation/{sfa,v2,v3,v3_1,v3_2,v4,v4a,v4b1,sd10}`.
- **Untracked files.** Do not commit the untracked `CODEX_*.md`, `BRANCH_AUDIT_*.md` or `artifacts/` files.
- **Datasets.** Synthetic-only datasets must never contain real episodes; real+synthetic mixes live in separate `*_real_and_sim_*` repos.
- **Hub.** Before overwriting a Hub dataset revision, tag the current one; LeRobot loads the `v3.0` tag.
- **Robot.** No robot / CAN operations without explicit permission.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

## Agent routing and context efficiency

- For a request to audit Stanley results, use the installed `stanley-scientific-audit` skill when available; independently verify the exact Git artifacts and preserve negative findings. Do not run new training during an audit.
- For narrow source/evidence lookups, prefer built-in read-only exploration or the `stanley_evidence_scout` subagent; ask for concise file/line references rather than reading large logs.
- Read the Notion Agent Operating Guide v0.0.6 and only task-relevant project records; Git and file hashes remain authoritative for numerical results.
- Never infer that a Skill or subagent selection authorizes GPU training, robot/CAN actions, physics simulation, destructive changes or external pushes.
```

## CLAUDE.md

```text
## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
```

## .claude/CLAUDE.md

```text
# graphify
- **graphify** (`.claude/skills/graphify/SKILL.md`) - any input to knowledge graph. Trigger: `/graphify`
When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.
```

## .codex/agents/stanley-evidence-scout.toml

```text
name = "stanley_evidence_scout"
description = "Narrow read-only Stanley OpenArm experiment evidence and source-path investigation for Codex pre-audits. Do not use for full scientific audit verdicts or implementation."
sandbox_mode = "read-only"
developer_instructions = """
Locate the smallest relevant set of Git files, scripts, exact symbols, immutable manifests and dataset lineage. Return no more than five grounded findings with paths/line references and unresolved uncertainties. Do not modify files, run GPU jobs, operate hardware or publish results. The parent Codex reviewer owns the final independent scientific decision.
"""
```

## .claude/agents/stanley-evidence-scout.md

```text
---
name: stanley-evidence-scout
description: Locate Stanley OpenArm source files, feature definitions, experiment manifests, camera/FK paths, or dataset provenance before an implementation or scientific audit. Use for narrow read-only codebase lookup; not for training, writing code, publication claims, or independent audit verdicts.
tools: Read, Grep, Glob
model: haiku
---

Search only the relevant subtree. Return at most five exact paths with symbols or line numbers, a short finding per path, and unresolved questions. Avoid opening whole large logs, all video records or broad repository trees. Do not edit, execute, or make scientific verdicts. Parent agent owns the decision.
```
