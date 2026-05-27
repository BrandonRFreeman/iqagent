from __future__ import annotations

from itertools import combinations

from .models import AgentReport, EvaluatorConflict, EvaluatorReport


ANY_LAUNCH_BLOCKERS = (
    "do not launch",
    "block launch",
    "avoid launch",
    "defer launch",
    "stop launch",
)
BROAD_LAUNCH_BLOCKERS = (
    "block broad launch",
    "do not launch broadly",
    "before scale",
    "before scaling",
    "before general release",
)
BROAD_LAUNCH_APPROVALS = (
    "launch immediately",
    "launch now",
    "ship now",
    "full rollout",
    "broad launch",
    "general release",
)
PILOT_APPROVALS = ("pilot", "narrow cohort", "gated")


class RuleBasedEvaluator:
    """Cheap quality gate for contradiction and confidence issues."""

    def evaluate(self, reports: list[AgentReport]) -> EvaluatorReport:
        contradictions: list[EvaluatorConflict] = []
        unsupported_claims: list[str] = []
        overconfidence_warnings: list[str] = []
        recommended_followup: list[str] = []

        for left, right in combinations(reports, 2):
            if self._recommendations_conflict(left.recommended_next_action, right.recommended_next_action):
                contradictions.append(
                    EvaluatorConflict(
                        agents_in_conflict=[left.agent_name, right.agent_name],
                        issue=(
                            f"{left.agent_name} recommends '{left.recommended_next_action}' "
                            f"while {right.agent_name} recommends '{right.recommended_next_action}'."
                        ),
                        severity="high",
                        resolution_needed=True,
                    )
                )

        for report in reports:
            if report.confidence >= 0.9 and not any(claim.evidence for claim in report.claims):
                overconfidence_warnings.append(
                    f"{report.agent_name} has high report confidence without supporting evidence."
                )

            for claim in report.claims:
                if claim.confidence >= 0.8 and not claim.evidence:
                    unsupported_claims.append(
                        f"{report.agent_name} made a high-confidence claim without evidence: {claim.text}"
                    )

        if contradictions:
            recommended_followup.append("Resolve action-level contradictions before execution.")
        if unsupported_claims:
            recommended_followup.append("Downgrade or validate unsupported high-confidence claims.")
        if overconfidence_warnings:
            recommended_followup.append("Require evidence or lower confidence where support is weak.")

        return EvaluatorReport(
            contradictions=contradictions,
            unsupported_claims=unsupported_claims,
            overconfidence_warnings=overconfidence_warnings,
            recommended_followup=recommended_followup,
        )

    def _recommendations_conflict(self, left: str, right: str) -> bool:
        left_profile = self._action_profile(left)
        right_profile = self._action_profile(right)

        if left_profile["approves_broad_launch"] and (
            right_profile["blocks_any_launch"] or right_profile["blocks_broad_launch"]
        ):
            return True
        if right_profile["approves_broad_launch"] and (
            left_profile["blocks_any_launch"] or left_profile["blocks_broad_launch"]
        ):
            return True
        if left_profile["blocks_any_launch"] and (
            right_profile["approves_broad_launch"] or right_profile["approves_pilot"]
        ):
            return True
        if right_profile["blocks_any_launch"] and (
            left_profile["approves_broad_launch"] or left_profile["approves_pilot"]
        ):
            return True
        return False

    def _action_profile(self, action: str) -> dict[str, bool]:
        text = action.lower()
        return {
            "blocks_any_launch": any(marker in text for marker in ANY_LAUNCH_BLOCKERS)
            and "broad launch" not in text,
            "blocks_broad_launch": any(marker in text for marker in BROAD_LAUNCH_BLOCKERS),
            "approves_broad_launch": any(marker in text for marker in BROAD_LAUNCH_APPROVALS),
            "approves_pilot": any(marker in text for marker in PILOT_APPROVALS),
        }
