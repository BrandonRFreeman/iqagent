# iqagents

`iqagents` is a minimal, dependency-light Python scaffold for a governed multi-agent system:

- independent specialist passes
- curated cross-agent digests
- revision passes
- evaluator-driven contradiction checks
- main-agent synthesis
- selective private and shared memory writes

It is intentionally small enough to inspect end-to-end.

## Run The Demo

```bash
PYTHONPATH=src python3 -m iqagents.examples
```

For the full blackboard and memory dump:

```bash
FULL_STATE=1 PYTHONPATH=src python3 -m iqagents.examples
```

## Run The Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Architecture

The runtime loop is:

1. Main brief enters shared state.
2. Specialists produce first-pass `AgentReport` outputs.
3. Router builds relevance-filtered `PeerDigestEntry` inputs.
4. Specialists revise with peer evidence, not peer authority.
5. Evaluator flags contradictions, unsupported claims, and overconfidence.
6. Main synthesis emits a `FinalDecision`.
7. Memory store persists selective private and shared writes.

## Files

- `src/iqagents/models.py`: typed contracts and shared state
- `src/iqagents/memory.py`: simple in-memory shared/private memory
- `src/iqagents/evaluator.py`: rule-based contradiction and quality checks
- `src/iqagents/orchestrator.py`: first pass, routing, revision, synthesis loop
- `src/iqagents/demo_backend.py`: deterministic backend for local execution
- `src/iqagents/examples.py`: runnable example team
- `tests/test_orchestrator.py`: coverage for routing, evaluation, and end-to-end flow
