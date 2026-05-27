from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from iqagents.backend_openai import OpenAIResponsesBackend
from iqagents.cli import main as cli_main
from iqagents.demo_backend import DemoBackend, default_agents
from iqagents.evaluator import RuleBasedEvaluator
from iqagents.memory import InMemoryMemoryStore, JsonFileMemoryStore
from iqagents.models import AgentReport, AgentSpec, Claim, MemoryWrite
from iqagents.orchestrator import AgentTeam, build_digest_for_agent


class RecordingBackend(DemoBackend):
    def __init__(self) -> None:
        self.prompts: list[tuple[str, str]] = []

    def generate(self, prompt: str, schema: type[object], *, context: dict[str, object]) -> object:
        self.prompts.append((str(context["stage"]), prompt))
        return super().generate(prompt, schema, context=context)


class FakeResponse:
    def __init__(self, output_text: str, refusal: str | None = None) -> None:
        self.output_text = output_text
        self.refusal = refusal


class FakeResponsesAPI:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.requests: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> FakeResponse:
        self.requests.append(kwargs)
        return self.response


class FakeOpenAIClient:
    def __init__(self, response: FakeResponse) -> None:
        self.responses = FakeResponsesAPI(response)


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


class MemoryTests(unittest.TestCase):
    def test_json_file_memory_store_persists_entries(self) -> None:
        with TemporaryDirectory() as temp_dir:
            memory_path = Path(temp_dir) / "memory.json"
            store = JsonFileMemoryStore(memory_path)
            store.write(
                MemoryWrite(
                    namespace="shared_memory",
                    kind="decision",
                    content="Use a pilot.",
                    source_agent="Main Agent",
                    confidence=0.8,
                )
            )

            reloaded = JsonFileMemoryStore(memory_path)
            self.assertEqual(len(reloaded.read("shared_memory")), 1)
            self.assertEqual(reloaded.read("shared_memory")[0].content, "Use a pilot.")

    def test_prompt_includes_private_and_shared_memory(self) -> None:
        memory = InMemoryMemoryStore()
        memory.write(
            MemoryWrite(
                namespace="shared_memory",
                kind="lesson",
                content="Require explicit thresholds before scaling.",
                source_agent="Main Agent",
                confidence=0.82,
            )
        )
        memory.write(
            MemoryWrite(
                namespace="strategy_memory",
                kind="validated_claim",
                content="Staged plans reduce downside.",
                source_agent="Strategy Agent",
                confidence=0.81,
            )
        )
        backend = RecordingBackend()
        team = AgentTeam(
            agents=default_agents(),
            backend=backend,
            memory_store=memory,
        )

        team.run("Launch carefully.")

        first_strategy_prompt = next(
            prompt
            for stage, prompt in backend.prompts
            if stage == "first_pass" and "You are Strategy Agent." in prompt
        )
        self.assertIn("Require explicit thresholds before scaling.", first_strategy_prompt)
        self.assertIn("Staged plans reduce downside.", first_strategy_prompt)


class OpenAIBackendTests(unittest.TestCase):
    def test_backend_sends_json_schema_request_and_parses_output(self) -> None:
        fake_client = FakeOpenAIClient(
            FakeResponse(
                json.dumps(
                    {
                        "agent_name": "Research Agent",
                        "primary_purpose": "Research",
                        "task_understood": "Understand the mission.",
                        "independent_judgment": "A pilot is best.",
                        "claims": [
                            {
                                "text": "The pilot closes the evidence gap.",
                                "confidence": 0.8,
                                "evidence": ["support logs"],
                                "assumptions": ["sample is representative"],
                                "relevant_to_agents": ["Strategy Agent"],
                            }
                        ],
                        "risks_or_limits": ["Evidence is incomplete."],
                        "questions_for_other_agents": ["Strategy Agent: how small should the pilot be?"],
                        "recommended_next_action": "Run a pilot.",
                        "confidence": 0.81,
                        "failure_mode_warning": "Can over-research.",
                        "revision_notes": [],
                    }
                )
            )
        )
        backend = OpenAIResponsesBackend(
            model="gpt-5.4-nano",
            client=fake_client,
            reasoning_effort="low",
        )

        report = backend.generate("Return an AgentReport.", AgentReport, context={})

        self.assertEqual(report.agent_name, "Research Agent")
        request = fake_client.responses.requests[0]
        self.assertEqual(request["model"], "gpt-5.4-nano")
        self.assertEqual(request["reasoning"], {"effort": "low"})
        self.assertEqual(request["text"]["format"]["type"], "json_schema")
        self.assertEqual(request["text"]["format"]["strict"], True)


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

    def test_cli_demo_run_writes_artifact_and_memory(self) -> None:
        with TemporaryDirectory() as temp_dir:
            memory_path = Path(temp_dir) / "memory.json"
            artifact_path = Path(temp_dir) / "run.json"
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                exit_code = cli_main(
                    [
                        "run",
                        "Launch a new onboarding flow without avoidable risk.",
                        "--backend",
                        "demo",
                        "--memory-file",
                        str(memory_path),
                        "--output-file",
                        str(artifact_path),
                        "--json",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertTrue(memory_path.exists())
            self.assertTrue(artifact_path.exists())

            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            output = json.loads(stdout.getvalue())
            self.assertEqual(output["artifact_path"], str(artifact_path))
            self.assertIn("state", artifact)
            self.assertIn("memory", artifact)


if __name__ == "__main__":
    unittest.main()
