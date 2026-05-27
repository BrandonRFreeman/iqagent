from __future__ import annotations

import json
from typing import Any

from .models import AgentReport, FinalDecision


class OpenAIResponsesBackend:
    """Structured-output backend using the OpenAI Responses API."""

    name = "openai_responses"

    def __init__(
        self,
        model: str,
        *,
        client: Any | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self._client = client
        self.reasoning_effort = reasoning_effort

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The OpenAI Python SDK is not installed. Install the project dependencies first."
                ) from exc
            self._client = OpenAI()
        return self._client

    def generate(
        self,
        prompt: str,
        schema: type[Any],
        *,
        context: dict[str, Any],
    ) -> Any:
        del context

        request: dict[str, Any] = {
            "model": self.model,
            "input": [{"role": "user", "content": prompt}],
            "text": {"format": self._response_format(schema)},
        }
        if self.reasoning_effort is not None:
            request["reasoning"] = {"effort": self.reasoning_effort}

        response = self.client.responses.create(**request)
        refusal = getattr(response, "refusal", None)
        if refusal:
            raise RuntimeError(f"Model refused the request: {refusal}")

        output_text = getattr(response, "output_text", None)
        if not output_text:
            raise RuntimeError("The model returned no structured output text.")

        payload = json.loads(output_text)
        if schema is AgentReport:
            return AgentReport.from_dict(payload)
        if schema is FinalDecision:
            return FinalDecision.from_dict(payload)
        raise ValueError(f"Unsupported schema: {schema!r}")

    def _response_format(self, schema: type[Any]) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "name": schema.__name__.lower(),
            "strict": True,
            "schema": self._schema_body(schema),
        }

    def _schema_body(self, schema: type[Any]) -> dict[str, Any]:
        if schema is AgentReport:
            return {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "agent_name",
                    "primary_purpose",
                    "task_understood",
                    "independent_judgment",
                    "claims",
                    "risks_or_limits",
                    "questions_for_other_agents",
                    "recommended_next_action",
                    "confidence",
                    "failure_mode_warning",
                    "revision_notes",
                ],
                "properties": {
                    "agent_name": {"type": "string"},
                    "primary_purpose": {"type": "string"},
                    "task_understood": {"type": "string"},
                    "independent_judgment": {"type": "string"},
                    "claims": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/claim"},
                    },
                    "risks_or_limits": {"type": "array", "items": {"type": "string"}},
                    "questions_for_other_agents": {"type": "array", "items": {"type": "string"}},
                    "recommended_next_action": {"type": "string"},
                    "confidence": {"type": "number"},
                    "failure_mode_warning": {"type": "string"},
                    "revision_notes": {"type": "array", "items": {"type": "string"}},
                },
                "$defs": {
                    "claim": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "text",
                            "confidence",
                            "evidence",
                            "assumptions",
                            "relevant_to_agents",
                        ],
                        "properties": {
                            "text": {"type": "string"},
                            "confidence": {"type": "number"},
                            "evidence": {"type": "array", "items": {"type": "string"}},
                            "assumptions": {"type": "array", "items": {"type": "string"}},
                            "relevant_to_agents": {"type": "array", "items": {"type": "string"}},
                        },
                    }
                },
            }

        if schema is FinalDecision:
            return {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "decision",
                    "rationale",
                    "supporting_agent_inputs",
                    "tradeoffs",
                    "unresolved_conflicts",
                    "next_actions",
                    "memory_writes",
                ],
                "properties": {
                    "decision": {"type": "string"},
                    "rationale": {"type": "string"},
                    "supporting_agent_inputs": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/supporting_input"},
                    },
                    "tradeoffs": {"type": "array", "items": {"type": "string"}},
                    "unresolved_conflicts": {"type": "array", "items": {"type": "string"}},
                    "next_actions": {"type": "array", "items": {"type": "string"}},
                    "memory_writes": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/memory_write"},
                    },
                },
                "$defs": {
                    "supporting_input": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["agent", "used_for"],
                        "properties": {
                            "agent": {"type": "string"},
                            "used_for": {"type": "string"},
                        },
                    },
                    "memory_write": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "namespace",
                            "kind",
                            "content",
                            "source_agent",
                            "confidence",
                            "metadata",
                        ],
                        "properties": {
                            "namespace": {"type": "string"},
                            "kind": {"type": "string"},
                            "content": {"type": "string"},
                            "source_agent": {"type": "string"},
                            "confidence": {"type": "number"},
                            "metadata": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {},
                            },
                        },
                    },
                },
            }

        raise ValueError(f"Unsupported schema: {schema!r}")
