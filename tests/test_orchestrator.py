from __future__ import annotations

import unittest

from iqagents.demo_backend import DemoBackend, default_agents
from iqagents.evaluator import RuleBasedEvaluator
from iqagents.memory import InMemoryMemoryStore
from iqagents.models import AgentReport, AgentSpec, Claim
from iqagents.orchestrator import AgentTeam, build_digest_for_agent


class DigestTests(unittest.TestCase):
    def test_digest_filters_by_relevance_and_direct_questions(self) -> None:
        receiver = AgentSpec(
            name="Strategy Agent",
            primary_purpose="plan",
            scope=[],
            out_of_scope=[],
            standards=[],
            failure_modes=[],
            memory_namespace="strategy_memory",
        )
        reports = [
            AgentReport(
                agent_name="Research Agent",
                primary_purpose="research",
                task_understood="test",
                independent_judgment="facts",
                claims=[
                    Claim(
                        text="Relevant claim",
                        confidence=0.7,
                        relevant_to_agents=["Strategy Agent"],
                    ),
                    Claim(
                        text="Irrelevant claim",
                        confidence=0.7,
                        relevant_to_agents=["Execution Agent"],
                    ),
                ],
                risks_or_limits=[],
                questions_for_other_agents=["Strategy Agent: answer this."],
                recommended_next_action="Do a thing.",
                confidence=0.8,
                failure_mode_warning="none",
            )
        ]

        digest = build_digest_for_agent(receiver, reports)
        self.assertEqual(len(digest), 1)
        self.assertEqual(digest[0].from_agent, "Research Agent")
        self.assertEqual(len(digest[0].relevant_claims), 1)
        self.assertEqual(digest[0].relevant_claims[0].text, "Relevant claim")
        self.assertEqual(digest[0].questions_for_you, ["Strategy Agent: answer this."])


class EvaluatorTests(unittest.TestCase):
    def test_evaluator_flags_conflicts_and_unsupported_claims(self) -> None:
        evaluator = RuleBasedEvaluator()
        reports = [
            AgentReport(
                agent_name="Strategy Agent",
                primary_purpose="plan",
                task_understood="launch",
                independent_judgment="Ship now.",
                claims=[Claim(text="We should launch now.", confidence=0.95)],
                risks_or_limits=[],
                questions_for_other_agents=[],
                recommended_next_action="Launch immediately.",
                confidence=0.92,
                failure_mode_warning="none",
            ),
            AgentReport(
                agent_name="Risk Agent",
                primary_purpose="risk",
                task_understood="launch",
                independent_judgment="Do not ship.",
                claims=[Claim(text="This creates high downside.", confidence=0.85, evidence=["no rollback plan"])],
                risks_or_limits=[],
                questions_for_other_agents=[],
                recommended_next_action="Do not launch until observability exists.",
                confidence=0.88,
                failure_mode_warning="none",
            ),
        ]

        report = evaluator.evaluate(reports)
        self.assertEqual(len(report.contradictions), 1)
        self.assertEqual(len(report.unsupported_claims), 1)
        self.assertEqual(len(report.overconfidence_warnings), 1)

    def test_evaluator_does_not_flag_aligned_gated_pilot_actions(self) -> None:
        evaluator = RuleBasedEvaluator()
        reports = [
            AgentReport(
                agent_name="Strategy Agent",
                primary_purpose="plan",
                task_understood="launch",
                independent_judgment="Run a gated pilot.",
                claims=[Claim(text="A pilot is the right shape.", confidence=0.75, evidence=["reversible scope"])],
                risks_or_limits=[],
                questions_for_other_agents=[],
                recommended_next_action="Approve a gated pilot plan with explicit success thresholds.",
                confidence=0.8,
                failure_mode_warning="none",
            ),
            AgentReport(
                agent_name="Risk Agent",
                primary_purpose="risk",
                task_understood="launch",
                independent_judgment="Only a controlled pilot is acceptable.",
                claims=[Claim(text="Broad launch should stay blocked.", confidence=0.8, evidence=["no rollback coverage"])],
                risks_or_limits=[],
                questions_for_other_agents=[],
                recommended_next_action="Block broad launch, allow only a controlled pilot with rollback ownership.",
                confidence=0.84,
                failure_mode_warning="none",
            ),
        ]

        report = evaluator.evaluate(reports)
        self.assertEqual(report.contradictions, [])


class EndToEndTests(unittest.TestCase):
    def test_team_runs_full_governed_loop(self) -> None:
        memory = InMemoryMemoryStore()
        team = AgentTeam(
            agents=default_agents(),
            backend=DemoBackend(),
            memory_store=memory,
        )

        state = team.run(
            "Launch a new onboarding flow without creating avoidable user risk."
        )

        self.assertEqual(len(state.first_pass_reports), 4)
        self.assertEqual(len(state.revised_reports), 4)
        self.assertIsNotNone(state.evaluator_report)
        self.assertIsNotNone(state.final_decision)
        self.assertIn("gated pilot", state.final_decision.decision.lower())
        self.assertGreaterEqual(len(state.memory_writes), 2)
        self.assertIn("shared_memory", memory.dump())
        self.assertIn("risk_memory", memory.dump())

        strategy_report = next(
            report for report in state.revised_reports if report.agent_name == "Strategy Agent"
        )
        self.assertTrue(strategy_report.revision_notes)


if __name__ == "__main__":
    unittest.main()
