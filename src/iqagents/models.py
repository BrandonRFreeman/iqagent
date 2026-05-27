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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentSpec:
        return cls(
            name=data["name"],
            primary_purpose=data["primary_purpose"],
            scope=list(data.get("scope", [])),
            out_of_scope=list(data.get("out_of_scope", [])),
            standards=list(data.get("standards", [])),
            failure_modes=list(data.get("failure_modes", [])),
            memory_namespace=data["memory_namespace"],
        )


@dataclass(slots=True)
class Claim(Serializable):
    text: str
    confidence: float
    evidence: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    relevant_to_agents: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_probability("Claim.confidence", self.confidence)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Claim:
        return cls(
            text=data["text"],
            confidence=float(data["confidence"]),
            evidence=list(data.get("evidence", [])),
            assumptions=list(data.get("assumptions", [])),
            relevant_to_agents=list(data.get("relevant_to_agents", [])),
        )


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentReport:
        return cls(
            agent_name=data["agent_name"],
            primary_purpose=data["primary_purpose"],
            task_understood=data["task_understood"],
            independent_judgment=data["independent_judgment"],
            claims=[Claim.from_dict(item) for item in data.get("claims", [])],
            risks_or_limits=list(data.get("risks_or_limits", [])),
            questions_for_other_agents=list(data.get("questions_for_other_agents", [])),
            recommended_next_action=data["recommended_next_action"],
            confidence=float(data["confidence"]),
            failure_mode_warning=data["failure_mode_warning"],
            revision_notes=list(data.get("revision_notes", [])),
        )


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PeerDigestEntry:
        return cls(
            from_agent=data["from_agent"],
            summary=data["summary"],
            relevant_claims=[Claim.from_dict(item) for item in data.get("relevant_claims", [])],
            questions_for_you=list(data.get("questions_for_you", [])),
            sender_confidence=float(data["sender_confidence"]),
            sender_failure_mode_warning=data["sender_failure_mode_warning"],
        )


@dataclass(slots=True)
class EvaluatorConflict(Serializable):
    agents_in_conflict: list[str]
    issue: str
    severity: str
    resolution_needed: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluatorConflict:
        return cls(
            agents_in_conflict=list(data.get("agents_in_conflict", [])),
            issue=data["issue"],
            severity=data["severity"],
            resolution_needed=bool(data["resolution_needed"]),
        )


@dataclass(slots=True)
class EvaluatorReport(Serializable):
    contradictions: list[EvaluatorConflict] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    overconfidence_warnings: list[str] = field(default_factory=list)
    recommended_followup: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluatorReport:
        return cls(
            contradictions=[EvaluatorConflict.from_dict(item) for item in data.get("contradictions", [])],
            unsupported_claims=list(data.get("unsupported_claims", [])),
            overconfidence_warnings=list(data.get("overconfidence_warnings", [])),
            recommended_followup=list(data.get("recommended_followup", [])),
        )


@dataclass(slots=True)
class SupportingInput(Serializable):
    agent: str
    used_for: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SupportingInput:
        return cls(agent=data["agent"], used_for=data["used_for"])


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryWrite:
        return cls(
            namespace=data["namespace"],
            kind=data["kind"],
            content=data["content"],
            source_agent=data["source_agent"],
            confidence=float(data["confidence"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class FinalDecision(Serializable):
    decision: str
    rationale: str
    supporting_agent_inputs: list[SupportingInput] = field(default_factory=list)
    tradeoffs: list[str] = field(default_factory=list)
    unresolved_conflicts: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    memory_writes: list[MemoryWrite] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FinalDecision:
        return cls(
            decision=data["decision"],
            rationale=data["rationale"],
            supporting_agent_inputs=[
                SupportingInput.from_dict(item)
                for item in data.get("supporting_agent_inputs", [])
            ],
            tradeoffs=list(data.get("tradeoffs", [])),
            unresolved_conflicts=list(data.get("unresolved_conflicts", [])),
            next_actions=list(data.get("next_actions", [])),
            memory_writes=[MemoryWrite.from_dict(item) for item in data.get("memory_writes", [])],
        )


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SharedState:
        return cls(
            mission=data["mission"],
            constraints=list(data.get("constraints", [])),
            user_preferences=list(data.get("user_preferences", [])),
            first_pass_reports=[AgentReport.from_dict(item) for item in data.get("first_pass_reports", [])],
            cross_agent_digests={
                agent_name: [PeerDigestEntry.from_dict(item) for item in entries]
                for agent_name, entries in data.get("cross_agent_digests", {}).items()
            },
            revised_reports=[AgentReport.from_dict(item) for item in data.get("revised_reports", [])],
            evaluator_report=(
                None
                if data.get("evaluator_report") is None
                else EvaluatorReport.from_dict(data["evaluator_report"])
            ),
            final_decision=(
                None
                if data.get("final_decision") is None
                else FinalDecision.from_dict(data["final_decision"])
            ),
            unresolved_conflicts=list(data.get("unresolved_conflicts", [])),
            memory_writes=[MemoryWrite.from_dict(item) for item in data.get("memory_writes", [])],
        )
