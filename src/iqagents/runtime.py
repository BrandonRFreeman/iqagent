from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .defaults import DEFAULT_APP_DIR_NAME, default_agents
from .models import AgentSpec, SharedState


def default_app_dir() -> Path:
    return Path.home() / DEFAULT_APP_DIR_NAME


def default_memory_path() -> Path:
    return default_app_dir() / "memory.json"


def default_runs_dir() -> Path:
    return default_app_dir() / "runs"


def default_run_artifact_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return default_runs_dir() / f"run-{timestamp}.json"


def load_agent_specs(path: str | Path | None) -> list[AgentSpec]:
    if path is None:
        return default_agents()

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Agent config must be a JSON array.")
    return [AgentSpec.from_dict(item) for item in raw]


def build_run_artifact(
    state: SharedState,
    *,
    backend: str,
    model: str | None,
    memory_dump: dict[str, list[dict[str, object]]],
) -> dict[str, Any]:
    return {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "model": model,
        "state": state.to_dict(),
        "memory": memory_dump,
    }


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination
