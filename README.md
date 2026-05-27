# iqagent

`iqagent` is a CLI-first governed multi-agent runner.

It takes a mission, routes it through bounded specialist agents, performs a curated cross-agent revision loop, runs an evaluator pass, and emits a final decision plus durable memory and run artifacts.

## What It Does

- forces independent first-pass reasoning before cross-agent influence
- routes only relevant peer claims and questions to each agent
- preserves disagreements instead of flattening them
- stores shared and private memory across runs
- saves complete run artifacts for inspection
- supports a deterministic demo backend and a live OpenAI backend

## Install

```bash
python3 -m pip install -e .
```

For the live backend, export an OpenAI API key first:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

## Quickstart

Run the real product path with the OpenAI backend:

```bash
iqagent run "Decide whether to launch the onboarding rewrite this week." \
  --constraint "Keep rollout risk bounded." \
  --preference "Preserve disagreement." \
  --preference "Bias toward practical next actions."
```

Run locally without an API key:

```bash
iqagent run "Decide whether to launch the onboarding rewrite this week." --backend demo
```

Print JSON instead of the human summary:

```bash
iqagent run "Evaluate the launch plan." --backend demo --json
```

Print the full saved artifact payload:

```bash
iqagent run "Evaluate the launch plan." --backend demo --json --full-state
```

Inspect durable memory:

```bash
iqagent memory
iqagent memory --json
iqagent memory --namespace shared_memory
```

## Defaults

- default backend: `openai`
- default model: `gpt-5.4-nano`
- default memory file: `~/.iqagent/memory.json`
- default run artifact directory: `~/.iqagent/runs/`

The default model is intentionally cost-sensitive because this architecture makes multiple model calls per run.

## How A Run Works

1. Each specialist agent produces an independent `AgentReport`.
2. The router builds relevance-filtered `PeerDigestEntry` inputs.
3. Each specialist revises using peer evidence, not peer authority.
4. The evaluator flags contradictions, unsupported claims, and overconfidence.
5. The main synthesis emits a `FinalDecision`.
6. Durable shared and private memory writes are persisted.
7. A full run artifact is written to disk unless disabled.

## Agent Configuration

By default, the product uses four specialists:

- `Research Agent`
- `Strategy Agent`
- `Risk Agent`
- `Execution Agent`

You can supply your own agents file with `--agents-file`. It must be a JSON array of objects matching the `AgentSpec` shape:

```json
[
  {
    "name": "Research Agent",
    "primary_purpose": "Establish factual context, evidence quality, and open unknowns.",
    "scope": ["facts", "sources", "evidence"],
    "out_of_scope": ["final decision"],
    "standards": ["source quality", "specificity"],
    "failure_modes": ["over-researching"],
    "memory_namespace": "research_memory"
  }
]
```

## Product Surface

- `src/iqagents/cli.py`: CLI entrypoint and run/memory commands
- `src/iqagents/backend_openai.py`: live OpenAI Responses backend with structured outputs
- `src/iqagents/orchestrator.py`: independent pass, digest routing, revision loop, synthesis
- `src/iqagents/memory.py`: in-memory and JSON-backed durable memory stores
- `src/iqagents/runtime.py`: agent loading, default paths, run artifact helpers
- `src/iqagents/demo_backend.py`: deterministic backend for offline testing

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Notes

- The demo backend is useful for local development, tests, and prompt-shape inspection.
- The OpenAI backend uses the Responses API with structured JSON schema outputs.
- Memory is now read back into future prompts, not just written after the fact.
