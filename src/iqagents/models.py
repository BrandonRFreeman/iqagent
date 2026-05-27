from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any


def _validate_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {value!r}")


class Serializable:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass(slots=True)
class AgentSpec(Serializable):
    name: str
    primary_purpose: str
    scope: list[str]
    out_of_scope: list[str]
    standards: list[str]
    failure_modes: list[str]
    memory_namespace: str


@dataclass(slots=True)
class Claim(Serializable):
    text: str
    confidence: float
    evidence: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    relevant_to_agents: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_probability("Claim.confidence", self.confidence)


@dataclass(slots=True)
class AgentReport(Serializable):
    agent_name: str
    primary_purpose: str
    task_understood: str
    independent_judgment: str
    claims: list[Claim]
    risks_or_limits: list[str]
    questions_for_other_agents: list[str]
    recommended_next_action: str
    confidence: float
    failure_mode_warning: str
    revision_notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_probability("AgentReport.confidence", self.confidence)


@dataclass(slots=True)
class PeerDigestEntry(Serializable):
    from_agent: str
    summary: str
    relevant_claims: list[Claim]
    questions_for_you: list[str]
    sender_confidence: float
    sender_failure_mode_warning: str

    def __post_init__(self) -> None:
        _validate_probability("PeerDigestEntry.sender_confidence", self.sender_confidence)


@dataclass(slots=True)
class EvaluatorConflict(Serializable):
    agents_in_conflict: list[str]
    issue: str
    severity: str
    resolution_needed: bool


@dataclass(slots=True)
class EvaluatorReport(Serializable):
    contradictions: list[EvaluatorConflict] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    overconfidence_warnings: list[str] = field(default_factory=list)
    recommended_followup: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SupportingInput(Serializable):
    agent: str
    used_for: str


@dataclass(slots=True)
class MemoryWrite(Serializable):
    namespace: str
    kind: str
    content: str
    source_agent: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_probability("MemoryWrite.confidence", self.confidence)


@dataclass(slots=True)
class FinalDecision(Serializable):
    decision: str
    rationale: str
    supporting_agent_inputs: list[SupportingInput] = field(default_factory=list)
    tradeoffs: list[str] = field(default_factory=list)
    unresolved_conflicts: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    memory_writes: list[MemoryWrite] = field(default_factory=list)


@dataclass(slots=True)
class SharedState(Serializable):
    mission: str
    constraints: list[str] = field(default_factory=list)
    user_preferences: list[str] = field(default_factory=list)
    first_pass_reports: list[AgentReport] = field(default_factory=list)
    cross_agent_digests: dict[str, list[PeerDigestEntry]] = field(default_factory=dict)
    revised_reports: list[AgentReport] = field(default_factory=list)
    evaluator_report: EvaluatorReport | None = None
    final_decision: FinalDecision | None = None
    unresolved_conflicts: list[str] = field(default_factory=list)
    memory_writes: list[MemoryWrite] = field(default_factory=list)
