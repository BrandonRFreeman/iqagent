from __future__ import annotations

from .models import AgentSpec


DEFAULT_APP_DIR_NAME = ".iqagent"
DEFAULT_BACKEND = "openai"
DEFAULT_MODEL = "gpt-5.4-nano"
DEFAULT_SHARED_MEMORY_NAMESPACE = "shared_memory"


def default_agents() -> list[AgentSpec]:
    return [
        AgentSpec(
            name="Research Agent",
            primary_purpose="Establish factual context, evidence quality, and open unknowns.",
            scope=["facts", "sources", "evidence", "uncertainty", "open questions"],
            out_of_scope=["final decision", "execution planning", "risk prioritization"],
            standards=["source quality", "specificity", "uncertainty labeling", "recency"],
            failure_modes=["over-researching", "failing to synthesize", "treating weak evidence as strong"],
            memory_namespace="research_memory",
        ),
        AgentSpec(
            name="Strategy Agent",
            primary_purpose="Turn the mission into coherent plans, priorities, and tradeoffs.",
            scope=["planning", "prioritization", "tradeoffs", "sequencing"],
            out_of_scope=["raw research", "final authority", "implementation details"],
            standards=["coherence", "leverage", "feasibility", "mission alignment"],
            failure_modes=["over-abstracting", "ignoring friction", "assuming clean information"],
            memory_namespace="strategy_memory",
        ),
        AgentSpec(
            name="Risk Agent",
            primary_purpose="Identify failure modes, downside, fragility, and mitigation requirements.",
            scope=["risk", "fragility", "dependencies", "adversarial issues", "downside"],
            out_of_scope=["final decision", "optimizing only for speed"],
            standards=["severity", "probability", "mitigation", "specificity"],
            failure_modes=["overweighting downside", "causing paralysis", "treating all risks equally"],
            memory_namespace="risk_memory",
        ),
        AgentSpec(
            name="Execution Agent",
            primary_purpose="Convert plans into concrete actions, timelines, and operational steps.",
            scope=["implementation", "sequencing", "task breakdown", "resource needs"],
            out_of_scope=["mission definition", "deep research", "philosophical critique"],
            standards=["clarity", "doability", "sequencing", "resource awareness"],
            failure_modes=["rushing", "local optimization", "ignoring strategic context"],
            memory_namespace="execution_memory",
        ),
    ]
