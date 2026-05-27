from __future__ import annotations

import json
import os

from .defaults import default_agents
from .demo_backend import DemoBackend
from .memory import InMemoryMemoryStore
from .orchestrator import AgentTeam


def main() -> None:
    team = AgentTeam(
        agents=default_agents(),
        backend=DemoBackend(),
        memory_store=InMemoryMemoryStore(),
    )
    state = team.run(
        "Launch the new customer onboarding flow without creating avoidable risk.",
        constraints=["Keep scope small enough to inspect manually.", "Prefer fast learning over irreversible commitment."],
        user_preferences=["Preserve disagreement instead of flattening it.", "Bias toward practical next actions."],
    )
    if os.getenv("FULL_STATE") == "1":
        output = {
            "state": state.to_dict(),
            "memory": team.memory_store.dump(),
        }
    else:
        output = {
            "mission": state.mission,
            "first_pass_agents": [report.agent_name for report in state.first_pass_reports],
            "revised_agents": [report.agent_name for report in state.revised_reports],
            "evaluator": None if state.evaluator_report is None else state.evaluator_report.to_dict(),
            "final_decision": None if state.final_decision is None else state.final_decision.to_dict(),
            "memory_namespaces": sorted(team.memory_store.dump().keys()),
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
