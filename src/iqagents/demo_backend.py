from __future__ import annotations

from dataclasses import replace
from typing import Any

from .models import (
    AgentReport,
    AgentSpec,
    Claim,
    FinalDecision,
    MemoryWrite,
    SharedState,
    SupportingInput,
)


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


class DemoBackend:
    """
    Deterministic backend for local development.

    This keeps the architecture testable without requiring an external model API.
    Replace this class with a real structured-output backend in production.
    """

    def generate(self, prompt: str, schema: type[Any], *, context: dict[str, Any]) -> Any:
        del prompt

        stage = context["stage"]
        if schema is AgentReport and stage == "first_pass":
            return self._first_pass(context["agent"], context["state"])
        if schema is AgentReport and stage == "revision":
            return self._revision(
                context["agent"],
                context["state"],
                context["first_report"],
                context["peer_digest"],
            )
        if schema is FinalDecision and stage == "synthesis":
            return self._synthesis(context["state"])
        raise ValueError(f"Unsupported schema/stage combination: {schema!r}, {stage!r}")

    def _first_pass(self, agent: AgentSpec, state: SharedState) -> AgentReport:
        mission = state.mission

        if agent.name == "Research Agent":
            return AgentReport(
                agent_name=agent.name,
                primary_purpose=agent.primary_purpose,
                task_understood=f"Establish the factual basis and unknowns for: {mission}",
                independent_judgment=(
                    "The largest evidence gap is around instrumentation and onboarding quality. "
                    "That makes a full commitment premature, but it does not block a measured pilot."
                ),
                claims=[
                    Claim(
                        text="Instrumentation and onboarding gaps are the main unknowns.",
                        confidence=0.84,
                        evidence=["activation events are not fully defined", "support feedback is not yet clustered"],
                        assumptions=["current samples reflect the next launch cohort"],
                        relevant_to_agents=["Strategy Agent", "Risk Agent", "Execution Agent"],
                    ),
                    Claim(
                        text="A time-boxed pilot can produce better evidence faster than more desk research.",
                        confidence=0.78,
                        evidence=["current uncertainty is operational, not conceptual"],
                        assumptions=["the pilot can be instrumented before launch"],
                        relevant_to_agents=["Strategy Agent", "Execution Agent"],
                    ),
                ],
                risks_or_limits=["The evidence base is directional rather than comprehensive."],
                questions_for_other_agents=[
                    "Strategy Agent: what is the smallest plan that still produces learning?",
                    "Execution Agent: what instrumentation must exist before any pilot starts?",
                ],
                recommended_next_action="Define pilot metrics and close the instrumentation gap before scale.",
                confidence=0.79,
                failure_mode_warning="Research Agent can over-prioritize information gathering over action.",
            )

        if agent.name == "Strategy Agent":
            return AgentReport(
                agent_name=agent.name,
                primary_purpose=agent.primary_purpose,
                task_understood=f"Turn the mission into a plan and priority stack: {mission}",
                independent_judgment=(
                    "The best path is a phased rollout that buys learning first and commitment second."
                ),
                claims=[
                    Claim(
                        text="A pilot-first plan preserves optionality while generating operational evidence.",
                        confidence=0.81,
                        evidence=["the mission appears reversible if staged"],
                        assumptions=["the launch can be segmented to a narrow cohort"],
                        relevant_to_agents=["Risk Agent", "Execution Agent"],
                    ),
                    Claim(
                        text="Broad rollout should depend on explicit success thresholds.",
                        confidence=0.76,
                        evidence=["without thresholds, the team will debate anecdotes"],
                        assumptions=["metrics can be captured during the pilot"],
                        relevant_to_agents=["Research Agent", "Execution Agent"],
                    ),
                ],
                risks_or_limits=["The plan depends on clear operating metrics."],
                questions_for_other_agents=[
                    "Risk Agent: which failure modes are severe enough to block a pilot?",
                    "Execution Agent: what is the shortest credible pilot plan?",
                ],
                recommended_next_action="Run a narrow pilot with explicit success thresholds.",
                confidence=0.8,
                failure_mode_warning="Strategy Agent can over-abstract and underweight implementation friction.",
            )

        if agent.name == "Risk Agent":
            return AgentReport(
                agent_name=agent.name,
                primary_purpose=agent.primary_purpose,
                task_understood=f"Identify downside and mitigation requirements for: {mission}",
                independent_judgment=(
                    "The dominant downside is launching without observability, rollback rules, and accountable owners."
                ),
                claims=[
                    Claim(
                        text="A broad launch without observability would create avoidable downside.",
                        confidence=0.88,
                        evidence=["unknown onboarding quality", "no validated rollback threshold"],
                        assumptions=["blast radius increases sharply after general release"],
                        relevant_to_agents=["Strategy Agent", "Execution Agent"],
                    ),
                    Claim(
                        text="A pilot is acceptable only if owners, guardrails, and rollback conditions exist first.",
                        confidence=0.82,
                        evidence=["risk falls when exposure is bounded and monitored"],
                        assumptions=["pilot scope remains narrow"],
                        relevant_to_agents=["Strategy Agent", "Execution Agent"],
                    ),
                ],
                risks_or_limits=["This view may overweight downside if the pilot remains tightly bounded."],
                questions_for_other_agents=[
                    "Execution Agent: who owns rollback and incident response during the pilot?",
                    "Strategy Agent: can the plan enforce a stop condition instead of optimistic continuation?",
                ],
                recommended_next_action="Do not launch broadly before observability, rollback, and ownership exist.",
                confidence=0.86,
                failure_mode_warning="Risk Agent can overweight downside and delay action unnecessarily.",
            )

        if agent.name == "Execution Agent":
            return AgentReport(
                agent_name=agent.name,
                primary_purpose=agent.primary_purpose,
                task_understood=f"Translate the mission into concrete steps: {mission}",
                independent_judgment=(
                    "A pilot is operationally feasible if the team locks metrics, ownership, and a rollback checklist first."
                ),
                claims=[
                    Claim(
                        text="The execution bottleneck is not coding, it is defining metrics and owners.",
                        confidence=0.83,
                        evidence=["pilot logistics are smaller than the decision surface around measurement"],
                        assumptions=["core implementation is already near-ready"],
                        relevant_to_agents=["Strategy Agent", "Risk Agent"],
                    ),
                    Claim(
                        text="A short checklist can materially reduce rollout mistakes.",
                        confidence=0.74,
                        evidence=["operational mistakes usually cluster around missing handoffs"],
                        assumptions=["the checklist is enforced"],
                        relevant_to_agents=["Risk Agent"],
                    ),
                ],
                risks_or_limits=["Timeline estimates will slip if ownership is unresolved."],
                questions_for_other_agents=[
                    "Research Agent: which metrics matter most in the first week?",
                    "Risk Agent: which checks are mandatory versus optional?",
                ],
                recommended_next_action="Create the pilot checklist, instrumentation tasks, and owner map.",
                confidence=0.81,
                failure_mode_warning="Execution Agent can rush and optimize locally without enough strategic context.",
            )

        raise ValueError(f"Unsupported agent: {agent.name}")

    def _revision(
        self,
        agent: AgentSpec,
        state: SharedState,
        first_report: AgentReport,
        peer_digest: list[Any],
    ) -> AgentReport:
        del state

        revision_notes: list[str] = []
        peer_summaries = " ".join(entry.summary.lower() for entry in peer_digest)

        if "instrumentation" in peer_summaries:
            revision_notes.append("Accepted peer evidence that instrumentation is the gating dependency.")
        if "pilot" in peer_summaries:
            revision_notes.append("Peer consensus supports a narrow pilot over a broad launch.")
        if "rollback" in peer_summaries:
            revision_notes.append("Rollback ownership is now treated as a first-class operating requirement.")

        revised = replace(first_report, revision_notes=revision_notes)

        if agent.name == "Strategy Agent":
            revised.independent_judgment = (
                "The plan should be a gated pilot: instrument first, run a narrow cohort, then expand only if "
                "predefined thresholds and rollback coverage are satisfied."
            )
            revised.recommended_next_action = (
                "Approve a gated pilot plan with explicit success thresholds, owners, and rollback criteria."
            )

        if agent.name == "Risk Agent":
            revised.independent_judgment = (
                "A pilot is acceptable, but only as a controlled test with observability, owners, and stop conditions "
                "in place before any exposure."
            )
            revised.recommended_next_action = (
                "Block broad launch, allow only a controlled pilot with observability and rollback ownership."
            )

        if agent.name == "Execution Agent":
            revised.independent_judgment = (
                "Execution should start with instrumentation, owner assignment, and a rollback rehearsal so the pilot "
                "can be run safely and measured cleanly."
            )
            revised.recommended_next_action = (
                "Sequence the work as instrumentation, owner map, rollback rehearsal, then pilot launch."
            )

        if agent.name == "Research Agent":
            revised.independent_judgment = (
                "The evidence supports a controlled pilot as the fastest way to resolve the remaining operational "
                "unknowns without overcommitting."
            )
            revised.recommended_next_action = (
                "Define the evidence plan for the pilot and require instrumentation before exposure."
            )

        return revised

    def _synthesis(self, state: SharedState) -> FinalDecision:
        decision = "Run a gated pilot instead of a broad launch."
        rationale = (
            "The specialist team converged on the same operating shape: learn through a narrow pilot, but only after "
            "instrumentation, ownership, and rollback conditions exist. Research narrowed the key unknowns, strategy "
            "defined the staged plan, risk set guardrails, and execution turned that into a sequence."
        )
        tradeoffs = [
            "This delays broad exposure in exchange for cleaner evidence and lower downside.",
            "The team accepts some upfront instrumentation cost to avoid ambiguous rollout data.",
        ]
        unresolved_conflicts = [
            conflict.issue for conflict in state.evaluator_report.contradictions
        ] if state.evaluator_report else []
        next_actions = [
            "Define success metrics and pilot cohort size.",
            "Implement instrumentation for the pilot funnel.",
            "Assign owners for rollback, support, and incident response.",
            "Run the pilot and review expansion criteria against the collected evidence.",
        ]
        memory_writes = [
            MemoryWrite(
                namespace="shared_memory",
                kind="decision",
                content=decision,
                source_agent="Main Agent",
                confidence=0.86,
                metadata={"mission": state.mission},
            ),
            MemoryWrite(
                namespace="shared_memory",
                kind="lesson",
                content="Require instrumentation, explicit thresholds, and rollback ownership before scaling a launch.",
                source_agent="Main Agent",
                confidence=0.84,
                metadata={"derived_from": [report.agent_name for report in state.revised_reports]},
            ),
        ]
        return FinalDecision(
            decision=decision,
            rationale=rationale,
            supporting_agent_inputs=[
                SupportingInput(agent="Research Agent", used_for="validated the main uncertainty and evidence plan"),
                SupportingInput(agent="Strategy Agent", used_for="defined the phased rollout logic"),
                SupportingInput(agent="Risk Agent", used_for="set the launch guardrails"),
                SupportingInput(agent="Execution Agent", used_for="sequenced the operational work"),
            ],
            tradeoffs=tradeoffs,
            unresolved_conflicts=unresolved_conflicts,
            next_actions=next_actions,
            memory_writes=memory_writes,
        )
