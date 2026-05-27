from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .backend_openai import OpenAIResponsesBackend
from .defaults import DEFAULT_BACKEND, DEFAULT_MODEL
from .demo_backend import DemoBackend
from .memory import JsonFileMemoryStore
from .orchestrator import AgentTeam
from .runtime import (
    build_run_artifact,
    default_memory_path,
    default_run_artifact_path,
    load_agent_specs,
    save_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="iqagent", description="Governed multi-agent mission runner.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the agent team on a mission.")
    run_parser.add_argument("mission", nargs="?", help="Mission or request to run.")
    run_parser.add_argument("--mission-file", help="Read the mission from a text file.")
    run_parser.add_argument(
        "--backend",
        choices=["demo", "openai"],
        default=DEFAULT_BACKEND,
        help="Which backend to use for agent cognition.",
    )
    run_parser.add_argument("--model", default=DEFAULT_MODEL, help="Model to use with the OpenAI backend.")
    run_parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        help="Optional reasoning effort hint for supported OpenAI models.",
    )
    run_parser.add_argument("--constraint", action="append", default=[], help="Constraint to add to the mission.")
    run_parser.add_argument(
        "--preference",
        action="append",
        default=[],
        help="User preference to add to the mission.",
    )
    run_parser.add_argument("--agents-file", help="Optional JSON file containing agent definitions.")
    run_parser.add_argument("--memory-file", help="Path to the persistent memory JSON file.")
    run_parser.add_argument("--output-file", help="Path to save the run artifact JSON file.")
    run_parser.add_argument("--no-save-run", action="store_true", help="Do not save a run artifact file.")
    run_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    run_parser.add_argument("--full-state", action="store_true", help="Print the full saved artifact payload.")
    run_parser.set_defaults(handler=run_command)

    memory_parser = subparsers.add_parser("memory", help="Inspect the persistent memory store.")
    memory_parser.add_argument("--memory-file", help="Path to the persistent memory JSON file.")
    memory_parser.add_argument("--namespace", help="Show only a single namespace.")
    memory_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    memory_parser.set_defaults(handler=memory_command)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


def run_command(args: argparse.Namespace) -> int:
    mission = _resolve_mission(args)
    memory_path = Path(args.memory_file) if args.memory_file else default_memory_path()
    memory_store = JsonFileMemoryStore(memory_path)
    agents = load_agent_specs(args.agents_file)
    backend = _build_backend(args)

    team = AgentTeam(
        agents=agents,
        backend=backend,
        memory_store=memory_store,
    )
    state = team.run(
        mission,
        constraints=args.constraint,
        user_preferences=args.preference,
    )

    artifact_path: Path | None = None
    artifact = build_run_artifact(
        state,
        backend=getattr(backend, "name", args.backend),
        model=getattr(backend, "model", None),
        memory_dump=memory_store.dump(),
    )
    if not args.no_save_run:
        artifact_path = save_json(args.output_file or default_run_artifact_path(), artifact)

    if args.json:
        if args.full_state:
            payload = artifact
            if artifact_path is not None:
                payload = dict(artifact)
                payload["artifact_path"] = str(artifact_path)
        else:
            payload = _json_summary(state, memory_path, artifact_path, backend)
        print(json.dumps(payload, indent=2))
        return 0

    print(_render_human_summary(state, memory_path, artifact_path, backend))
    return 0


def memory_command(args: argparse.Namespace) -> int:
    memory_path = Path(args.memory_file) if args.memory_file else default_memory_path()
    memory_store = JsonFileMemoryStore(memory_path)
    payload = memory_store.dump()
    if args.namespace is not None:
        payload = {args.namespace: payload.get(args.namespace, [])}

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(_render_memory_summary(memory_path, payload))
    return 0


def _resolve_mission(args: argparse.Namespace) -> str:
    if args.mission_file:
        return Path(args.mission_file).read_text(encoding="utf-8").strip()
    if args.mission:
        return args.mission.strip()
    raise SystemExit("Provide a mission argument or --mission-file.")


def _build_backend(args: argparse.Namespace) -> DemoBackend | OpenAIResponsesBackend:
    if args.backend == "demo":
        return DemoBackend()
    return OpenAIResponsesBackend(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
    )


def _json_summary(
    state,
    memory_path: Path,
    artifact_path: Path | None,
    backend: DemoBackend | OpenAIResponsesBackend,
) -> dict[str, object]:
    return {
        "mission": state.mission,
        "backend": getattr(backend, "name", backend.__class__.__name__),
        "model": getattr(backend, "model", None),
        "decision": None if state.final_decision is None else state.final_decision.decision,
        "next_actions": [] if state.final_decision is None else state.final_decision.next_actions,
        "unresolved_conflicts": list(state.unresolved_conflicts),
        "memory_file": str(memory_path),
        "artifact_path": None if artifact_path is None else str(artifact_path),
    }


def _render_human_summary(state, memory_path: Path, artifact_path: Path | None, backend) -> str:
    lines = [
        f"Mission: {state.mission}",
        f"Backend: {getattr(backend, 'name', backend.__class__.__name__)}"
        + (
            ""
            if getattr(backend, "model", None) is None
            else f" ({backend.model})"
        ),
        "",
        "Decision:",
        state.final_decision.decision if state.final_decision is not None else "No decision returned.",
    ]

    if state.final_decision is not None:
        lines.extend(
            [
                "",
                "Rationale:",
                state.final_decision.rationale,
                "",
                "Next actions:",
            ]
        )
        lines.extend([f"- {action}" for action in state.final_decision.next_actions])

    if state.unresolved_conflicts:
        lines.extend(["", "Unresolved conflicts:"])
        lines.extend([f"- {item}" for item in state.unresolved_conflicts])

    lines.extend(["", f"Memory file: {memory_path}"])
    if artifact_path is not None:
        lines.append(f"Run artifact: {artifact_path}")

    return "\n".join(lines)


def _render_memory_summary(memory_path: Path, payload: dict[str, list[dict[str, object]]]) -> str:
    lines = [f"Memory file: {memory_path}"]
    if not payload:
        lines.append("No stored memory.")
        return "\n".join(lines)

    for namespace, entries in payload.items():
        lines.extend(["", f"{namespace}:"])
        if not entries:
            lines.append("- empty")
            continue
        for entry in entries:
            content = entry.get("content", "")
            kind = entry.get("kind", "memory")
            confidence = entry.get("confidence", "")
            lines.append(f"- [{kind}] {content} ({confidence})")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
