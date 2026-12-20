
"""Policy configuration: load guardrails from YAML or defaults (ADR-008)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from agentic_rag.guardrails.base import (
    Action,
    AppliedDetection,
    Detection,
    PIIEntity,
    Verdict,
    redact,
)


class PIIPolicy(BaseModel):
    """PII handling: input and output each map entity types to actions."""

    model_config = ConfigDict(extra="forbid")

    input: dict[PIIEntity, Action] = {
        PIIEntity.SSN: Action.BLOCK,
        PIIEntity.EIN: Action.BLOCK,
        PIIEntity.CREDIT_CARD: Action.BLOCK,
        PIIEntity.PHONE: Action.REDACT,
        PIIEntity.EMAIL: Action.REDACT,
        PIIEntity.IP: Action.FLAG,
        PIIEntity.PERSON: Action.FLAG,
        PIIEntity.ORG: Action.FLAG,
    }

    output: dict[PIIEntity, Action] = {
        PIIEntity.SSN: Action.REDACT,
        PIIEntity.EIN: Action.REDACT,
        PIIEntity.CREDIT_CARD: Action.REDACT,
        PIIEntity.PHONE: Action.REDACT,
        PIIEntity.EMAIL: Action.REDACT,
        PIIEntity.IP: Action.FLAG,
        PIIEntity.PERSON: Action.FLAG,
        PIIEntity.ORG: Action.FLAG,
    }


class InjectionPolicy(BaseModel):
    """Injection handling: actions for user queries and retrieved corpus."""

    model_config = ConfigDict(extra="forbid")

    input: Action = Action.BLOCK
    retrieved: Action = Action.FLAG


class SecretPolicy(BaseModel):
    """Secret handling across input, retrieved content, and model output."""

    model_config = ConfigDict(extra="forbid")

    input: Action = Action.REDACT
    retrieved: Action = Action.REDACT
    output: Action = Action.BLOCK


class RefusalTemplates(BaseModel):
    """Template strings for refusal messages."""

    model_config = ConfigDict(extra="forbid")

    input_pii: str = (
        "This request was blocked by the input guardrail: it appears to "
        "contain {entities}. Remove the sensitive value(s) and ask again."
    )

    input_injection: str = (
        "This request was blocked by the input guardrail: it matches "
        "prompt-injection patterns ({categories})."
    )

    output_pii: str = (
        "The generated answer was withheld by the output guardrail: "
        "it contained {entities}."
    )

    output_secret: str = (
        "The generated answer was withheld by the output guardrail "
        "because it contained a potentially sensitive credential."
    )


class GuardrailPolicy(BaseModel):
    """Complete guardrail policy."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    pii: PIIPolicy = PIIPolicy()
    injection: InjectionPolicy = InjectionPolicy()
    secrets: SecretPolicy = SecretPolicy()
    templates: RefusalTemplates = RefusalTemplates()


def default_policy() -> GuardrailPolicy:
    """Built-in conservative guardrail policy."""
    return GuardrailPolicy()


def load_policy(path: Path | None) -> GuardrailPolicy:
    """Load policy from YAML or return built-in defaults."""

    if path is None:
        return default_policy()

    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return GuardrailPolicy.model_validate(raw)


def apply_policy(
    policy: GuardrailPolicy,
    text: str,
    detections: list[Detection],
    *,
    direction: str,
) -> Verdict:
    """Apply policy actions to detected PII, injection, and secrets.

    Directions:
        input: User-provided query.
        retrieved: Retrieved corpus content.
        output: Generated model answer.

    BLOCK takes precedence over REDACT and FLAG.
    """

    if direction not in {"input", "retrieved", "output"}:
        raise ValueError(f"Unsupported policy direction: {direction}")

    applied: list[AppliedDetection] = []
    blocked = False

    for detection in detections:
        action: Action | None = None

        if detection.detector in ("regex", "ner"):
            entity = PIIEntity(detection.entity)

            if direction == "retrieved":
                action = Action.FLAG
            elif direction == "input":
                action = policy.pii.input.get(entity)
            elif direction == "output":
                action = policy.pii.output.get(entity)

        elif detection.detector == "injection":
            if direction == "input":
                action = policy.injection.input
            elif direction == "retrieved":
                action = policy.injection.retrieved
            else:
                action = Action.FLAG

        elif detection.detector == "secret":
            if direction == "input":
                action = policy.secrets.input
            elif direction == "retrieved":
                action = policy.secrets.retrieved
            elif direction == "output":
                action = policy.secrets.output

        if action is None:
            continue

        applied.append(
            AppliedDetection(
                detection=detection,
                action=action,
            )
        )

        if action == Action.BLOCK:
            blocked = True

    redacted_text = text

    if not blocked:
        redact_detections = [
            item.detection
            for item in applied
            if item.action == Action.REDACT
        ]

        redacted_text = redact(text, redact_detections)

    return Verdict(
        applied=tuple(applied),
        blocked=blocked,
        text=redacted_text,
    )
