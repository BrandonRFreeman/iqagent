from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from .evaluator import RuleBasedEvaluator
from .memory import InMemoryMemoryStore
from .models import (
    AgentReport,
    AgentSpec,
    FinalDecision,
    MemoryWrite,
    PeerDigestEntry,
    SharedState,
)


T = TypeVar("T")


class StructuredBackend(Protocol):
    def generate(
        self,
        prompt: str,
        schema: type[T],
        *,
        context: dict[str, Any],
    ) -> T:
        ...


def build_first_pass_prompt(agent: AgentSpec, state: SharedState) -> str:
    return f"""
You are {agent.name}.

Primary purpose:
{agent.primary_purpose}

Scope:
{agent.scope}

Out of scope:
{agent.out_of_scope}

Standards:
{agent.standards}

Known failure modes:
{agent.failure_modes}

Mission:
{state.mission}

Constraints:
{state.constraints}

User preferences:
{state.user_preferences}

Give your independent judgment.
Do not infer other agents' answers.
Return a valid AgentReport.
""".strip()


def build_revision_prompt(
    agent: AgentSpec,
    state: SharedState,
    first_report: AgentReport,
    peer_digest: list[PeerDigestEntry],
) -> str:
    return f"""
You are {agent.name}.

Primary purpose:
{agent.primary_purpose}

Known failure modes:
{agent.failure_modes}

Mission:
{state.mission}

Your first-pass report:
{first_report.to_json()}

Relevant peer inputs:
{[entry.to_dict() for entry in peer_digest]}

Use peer outputs as evidence, not authority.
Update only when justified.
Preserve disagreement when it remains material.
Return a revised AgentReport.
""".strip()


def build_synthesis_prompt(state: SharedState) -> str:
    return f"""
You are the Main Agent.

Governing mission:
{state.mission}

Revised reports:
{[report.to_dict() for report in state.revised_reports]}

Evaluator report:
{None if state.evaluator_report is None else state.evaluator_report.to_dict()}

Synthesize one coherent FinalDecision.
Do not average opinions.
""".strip()


def build_digest_for_agent(
    receiving_agent: AgentSpec,
    reports: list[AgentReport],
) -> list[PeerDigestEntry]:
    digest: list[PeerDigestEntry] = []

    for report in reports:
        if report.agent_name == receiving_agent.name:
            continue

        relevant_claims = [
            claim
            for claim in report.claims
            if receiving_agent.name in claim.relevant_to_agents
        ]
        direct_questions = [
            question
            for question in report.questions_for_other_agents
            if receiving_agent.name.lower() in question.lower()
        ]

        if relevant_claims or direct_questions:
            digest.append(
                PeerDigestEntry(
                    from_agent=report.agent_name,
                    summary=report.independent_judgment,
                    relevant_claims=relevant_claims,
                    questions_for_you=direct_questions,
                    sender_confidence=report.confidence,
                    sender_failure_mode_warning=report.failure_mode_warning,
                )
            )

    return digest


@dataclass(slots=True)
class AgentTeam:
    agents: list[AgentSpec]
    backend: StructuredBackend
    evaluator: RuleBasedEvaluator = field(default_factory=RuleBasedEvaluator)
    memory_store: InMemoryMemoryStore = field(default_factory=InMemoryMemoryStore)

    def run(
        self,
        mission: str,
        *,
        constraints: list[str] | None = None,
        user_preferences: list[str] | None = None,
    ) -> SharedState:
        state = SharedState(
            mission=mission,
            constraints=constraints or [],
            user_preferences=user_preferences or [],
        )
        first_pass_by_agent: dict[str, AgentReport] = {}

        for agent in self.agents:
            report = self.backend.generate(
                build_first_pass_prompt(agent, state),
                AgentReport,
                context={
                    "stage": "first_pass",
                    "agent": agent,
                    "state": state,
                },
            )
            state.first_pass_reports.append(report)
            first_pass_by_agent[agent.name] = report

        for agent in self.agents:
            state.cross_agent_digests[agent.name] = build_digest_for_agent(
                receiving_agent=agent,
                reports=state.first_pass_reports,
            )

        for agent in self.agents:
            revised = self.backend.generate(
                build_revision_prompt(
                    agent,
                    state,
                    first_pass_by_agent[agent.name],
                    state.cross_agent_digests[agent.name],
                ),
                AgentReport,
                context={
                    "stage": "revision",
                    "agent": agent,
                    "state": state,
                    "first_report": first_pass_by_agent[agent.name],
                    "peer_digest": state.cross_agent_digests[agent.name],
                },
            )
            state.revised_reports.append(revised)

        state.evaluator_report = self.evaluator.evaluate(state.revised_reports)
        state.unresolved_conflicts = [
            conflict.issue
            for conflict in state.evaluator_report.contradictions
            if conflict.resolution_needed
        ]

        state.final_decision = self.backend.generate(
            build_synthesis_prompt(state),
            FinalDecision,
            context={
                "stage": "synthesis",
                "state": state,
            },
        )

        state.memory_writes = self._collect_memory_writes(state)
        self.memory_store.write_many(state.memory_writes)
        return state

    def _collect_memory_writes(self, state: SharedState) -> list[MemoryWrite]:
        writes: list[MemoryWrite] = []

        if state.final_decision is not None:
            writes.extend(state.final_decision.memory_writes)

        agent_specs = {agent.name: agent for agent in self.agents}
        for report in state.revised_reports:
            spec = agent_specs[report.agent_name]
            for claim in report.claims:
                if claim.confidence >= 0.8 and claim.evidence:
                    writes.append(
                        MemoryWrite(
                            namespace=spec.memory_namespace,
                            kind="validated_claim",
                            content=claim.text,
                            source_agent=report.agent_name,
                            confidence=claim.confidence,
                            metadata={
                                "evidence": list(claim.evidence),
                                "assumptions": list(claim.assumptions),
                            },
                        )
                    )

        return writes
