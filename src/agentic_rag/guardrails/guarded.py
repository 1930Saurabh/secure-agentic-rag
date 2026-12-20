"""Safety-sandwich wrapper: input scan pre-pipeline, output scan post-pipeline.

The GuardedPipeline wraps either a RAGPipeline (vanilla) or AgenticPipeline
(agentic), applying guardrails at three points:

1. INPUT: Scan the original question for PII and injection; apply policy.
   - If blocked: refuse immediately, write audit, return without running pipeline.
   - If redacted: pass redacted question to inner pipeline.

2. PIPELINE: Run inner.ask() or inner.ask_stream() on (possibly redacted) input.

3. RETRIEVED: For each context chunk, scan for injection patterns (audit-only,
   never mutate).

4. OUTPUT: Scan generated answer text for PII; apply policy.
   - If blocked: replace answer with refusal, write audit.
   - If redacted: apply redactions to final answer text.

5. AUDIT: Write one audit_v1 record per request, capturing input/output verdicts,
   detections, usage, latency, refusal reason, and answer hash. When audit is
   disabled, audit_path is None and no files are written.

Streaming: inner deltas are buffered and never exposed directly. The complete
answer is scanned first; only the guardrail-processed answer is emitted.

Design: eval/benchmarking paths construct pipelines directly and bypass this
wrapper (via --no-guardrails CLI flag), ensuring benchmarks measure the
underlying pipeline, not guardrail overhead.
"""

from __future__ import annotations

import dataclasses
import sys
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.state import AgentAnswer
from agentic_rag.config import Settings
from agentic_rag.guardrails.audit import AuditRecord, AuditWriter, ScanSummary, sha256_hex
from agentic_rag.guardrails.base import RefusalReason, Verdict
from agentic_rag.guardrails.injection import InjectionScanner
from agentic_rag.guardrails.pii import PIIScanner
from agentic_rag.guardrails.policy import apply_policy, load_policy
from agentic_rag.guardrails.refusal import render_refusal
from agentic_rag.guardrails.secrets import SecretScanner
from agentic_rag.observability import set_usage_attributes, tracer
from agentic_rag.observability.metrics import RequestMetric, metrics_store_for
from agentic_rag.pipeline.base import Answer, CitedChunk, StageTiming
from agentic_rag.pipeline.pipeline import RAGPipeline
from agentic_rag.providers.base import Usage
from agentic_rag.retrieval.base import RetrievalMode


@dataclasses.dataclass(frozen=True, slots=True)
class GuardedResult:
    """Result of a guarded ask() call.

    ``answer`` is the final Answer after all guardrail processing. ``agent``
    is set when the inner pipeline is agentic; its answer field is replaced
    with the final guardrail-processed answer. ``input_verdict`` is the policy
    verdict for the original question; ``output_verdict`` is None when input
    was blocked (pipeline never ran). ``retrieved_flagged_chunk_ids`` collects
    chunk IDs with injection detections (audit-only, text never mutated).
    ``audit_path`` is the file written by the audit writer, or None when
    auditing is disabled.
    """

    answer: Answer
    agent: AgentAnswer | None
    request_id: str
    input_verdict: Verdict
    output_verdict: Verdict | None
    retrieved_flagged_chunk_ids: tuple[str, ...]
    audit_path: Path | None


@dataclasses.dataclass(frozen=True, slots=True)
class GuardedStreamEvent:
    """Event from streaming guarded ask_stream() call.

    Text events carry ``delta``; the single terminal event carries the final
    ``result`` (GuardedResult with guardrails applied) and an empty delta.
    """

    delta: str = ""
    result: GuardedResult | None = None


def provider_model(provider: str, settings: Settings) -> str:
    """Resolve the model string for audit records.

    Mirrors evals/generation._get_provider_model without importing from evals
    (layering constraint). Returns the configured model name for the provider.
    """
    match provider:
        case "anthropic":
            config = settings.anthropic
            if config.backend == "bedrock" and config.bedrock_model:
                return config.bedrock_model
            return config.model
        case "openai":
            return settings.openai.model
        case "google":
            return settings.google.model
        case "ollama":
            return settings.ollama.model
        case _:
            return "unknown"


class GuardedPipeline:
    """Wraps RAGPipeline or AgenticPipeline with input/output guardrails.

    Applies the safety sandwich: scan input, run pipeline, scan retrieved
    chunks and output, apply policy, audit, and return a GuardedResult with
    both the processed answer and the inner AgentAnswer (if agentic).
    """

    def __init__(
        self,
        inner: RAGPipeline | AgenticPipeline,
        settings: Settings,
        *,
        provider: str,
        model: str,
        source: str = "cli",
    ) -> None:
        """Initialize the guarded pipeline.

        Args:
            inner: RAGPipeline or AgenticPipeline to wrap.
            settings: Application settings (guardrails, audit dirs, etc).
            provider: Provider name for audit records (e.g., "anthropic").
            model: Model identifier for audit records.
            source: Metrics source identifier (default "cli").
        """
        self.inner = inner
        self.settings = settings
        self.provider = provider
        self.model = model
        self.source = source

        self.policy = load_policy(settings.guardrails.policy_file)
        self.pii = PIIScanner(ner=settings.guardrails.ner)
        self.injection = InjectionScanner()
        self.secrets = SecretScanner()

        audit_dir = settings.guardrails.audit_dir or settings.data_dir / "audit"
        self.audit_writer = AuditWriter(audit_dir) if settings.guardrails.audit_enabled else None
        self.metrics = metrics_store_for(settings)


    async def ask(
        self, question: str, *, mode: RetrievalMode = RetrievalMode.HYBRID
    ) -> GuardedResult:
        """Answer a question with input, retrieved-content, and output guardrails."""

        request_id = uuid.uuid4().hex
        ts = datetime.now(UTC).isoformat()
        query_sha256 = sha256_hex(question)
        raw_query = question if self.settings.guardrails.log_raw_query else None

        with tracer().start_as_current_span("rag.request") as root_span:
            root_span.set_attribute("rag.request_id", request_id)
            root_span.set_attribute("rag.provider", self.provider)
            root_span.set_attribute("rag.model", self.model)
            root_span.set_attribute(
                "rag.pipeline",
                "agentic" if isinstance(self.inner, AgenticPipeline) else "vanilla",
            )
            root_span.set_attribute("rag.mode", mode.value)
            root_span.set_attribute("rag.rerank", self.inner.settings.rerank.mode)

            t_in_start = time.perf_counter()

            # INPUT: Scan PII, injection, and secrets.
            with tracer().start_as_current_span("guardrails.input") as input_span:
                input_detections = (
                    self.pii.scan(question)
                    + self.injection.scan(question)
                    + self.secrets.scan(question)
                )

                input_verdict = apply_policy(
                    self.policy, question, input_detections, direction="input"
                )

                input_redactions = sum(
                    1 for item in input_verdict.applied
                    if item.action.value == "redact"
                )

                input_span.set_attribute("guardrails.detections", len(input_detections))
                input_span.set_attribute("guardrails.blocked", input_verdict.blocked)
                input_span.set_attribute("guardrails.redactions", input_redactions)

            elapsed_in = time.perf_counter() - t_in_start

            # If input blocked, refuse immediately.
            if input_verdict.blocked:
                reason = RefusalReason.INPUT_PII

                for item in input_verdict.applied:
                    if item.detection.detector == "injection":
                        reason = RefusalReason.INPUT_INJECTION
                        break

                text = render_refusal(self.policy, reason, input_verdict.applied)

                answer = Answer(
                    text=text,
                    citations=[],
                    context=[],
                    usage=Usage.zero(),
                    timings=[StageTiming("guardrails_in", elapsed_in)],
                    refusal=True,
                    invalid_citations=[],
                    refusal_reason=reason.value,
                )

                audit_record = AuditRecord(
                    request_id=request_id,
                    ts=ts,
                    query_sha256=query_sha256,
                    raw_query=raw_query,
                    provider=self.provider,
                    model=self.model,
                    pipeline=(
                        "agentic" if isinstance(self.inner, AgenticPipeline) else "vanilla"
                    ),
                    mode=mode.value,
                    rerank=self.inner.settings.rerank.mode,
                    guardrails_enabled=True,
                    policy_version=self.policy.version,
                    ner=self.settings.guardrails.ner,
                    input_scan=ScanSummary(input_verdict.applied, input_verdict.blocked),
                    output_scan=None,
                    retrieved_flagged_chunk_ids=(),
                    chunk_ids=(),
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=None,
                    latency_s={"guardrails_in": elapsed_in, "total": elapsed_in},
                    refusal=True,
                    refusal_reason=reason.value,
                    answer_sha256=None,
                )

                audit_path = (
                    self.audit_writer.write(audit_record)
                    if self.audit_writer else None
                )

                if self.metrics is not None:
                    try:
                        metric = RequestMetric(
                            request_id=request_id,
                            ts=ts,
                            source=self.source,
                            provider=self.provider,
                            model=self.model,
                            pipeline=(
                                "agentic"
                                if isinstance(self.inner, AgenticPipeline)
                                else "vanilla"
                            ),
                            mode=mode.value,
                            rerank=self.inner.settings.rerank.mode,
                            input_tokens=0,
                            output_tokens=0,
                            cost_usd=None,
                            latency_s=elapsed_in,
                            stages={"guardrails_in": elapsed_in},
                            refusal=True,
                            refusal_reason=reason.value,
                        )
                        self.metrics.record(metric)
                    except Exception as exc:
                        print(f"metrics record failed: {exc}", file=sys.stderr)

                root_span.set_attribute("rag.refusal", True)
                root_span.set_attribute("rag.refusal_reason", reason.value)
                root_span.set_attribute("guardrails.retrieved_flagged_count", 0)

                return GuardedResult(
                    answer=answer,
                    agent=None,
                    request_id=request_id,
                    input_verdict=input_verdict,
                    output_verdict=None,
                    retrieved_flagged_chunk_ids=(),
                    audit_path=audit_path,
                )

            # PIPELINE: Run inner pipeline on the redacted input.
            result = await self.inner.ask(input_verdict.text, mode=mode)

            if isinstance(result, AgentAnswer):
                answer = result.answer
                agent_meta = result
            else:
                answer = result
                agent_meta = None

            # RETRIEVED: Inspect retrieved content for injection and secrets.
            # This is post-generation inspection, not pre-generation sanitization.
            retrieved_flagged_chunk_ids: list[str] = []

            for scored in answer.context:
                chunk_text = scored.chunk.text

                retrieved_detections = (
                    self.injection.scan(chunk_text)
                    + self.secrets.scan(chunk_text)
                )

                if retrieved_detections:
                    apply_policy(
                        self.policy,
                        chunk_text,
                        retrieved_detections,
                        direction="retrieved",
                    )
                    retrieved_flagged_chunk_ids.append(scored.chunk.chunk_id)

            # OUTPUT: Scan generated answer for PII and secrets.
            t_out_start = time.perf_counter()

            with tracer().start_as_current_span("guardrails.output") as output_span:
                output_detections = (
                    self.pii.scan(answer.text)
                    + self.secrets.scan(answer.text)
                )

                output_verdict = apply_policy(
                    self.policy,
                    answer.text,
                    output_detections,
                    direction="output",
                )

                output_redactions = sum(
                    1 for item in output_verdict.applied
                    if item.action.value == "redact"
                )

                output_span.set_attribute("guardrails.detections", len(output_detections))
                output_span.set_attribute("guardrails.blocked", output_verdict.blocked)
                output_span.set_attribute("guardrails.redactions", output_redactions)

            elapsed_out = time.perf_counter() - t_out_start

            # Determine final answer after output policy.
            if output_verdict.blocked:
                final_text = render_refusal(
                    self.policy,
                    RefusalReason.OUTPUT_PII,
                    output_verdict.applied,
                )
                refusal = True
                refusal_reason: str | None = RefusalReason.OUTPUT_PII.value
                final_citations: list[CitedChunk] = []
            else:
                final_text = output_verdict.text
                refusal = answer.refusal
                refusal_reason = (
                    RefusalReason.OUT_OF_CORPUS.value if answer.refusal else None
                )
                final_citations = answer.citations

            final_answer = dataclasses.replace(
                answer,
                text=final_text,
                refusal=refusal,
                refusal_reason=refusal_reason,
                citations=final_citations,
                timings=[
                    *answer.timings,
                    StageTiming("guardrails_in", elapsed_in),
                    StageTiming("guardrails_out", elapsed_out),
                ],
            )

            if agent_meta is not None:
                agent_out = dataclasses.replace(agent_meta, answer=final_answer)
            else:
                agent_out = None

            # AUDIT.
            answer_sha256 = (
                sha256_hex(final_answer.text)
                if final_answer.text and not input_verdict.blocked
                else None
            )

            latency_timings: dict[str, float] = {
                timing.stage: timing.seconds for timing in final_answer.timings
            }
            latency_timings["total"] = sum(timing.seconds for timing in final_answer.timings)

            audit_record = AuditRecord(
                request_id=request_id,
                ts=ts,
                query_sha256=query_sha256,
                raw_query=raw_query,
                provider=self.provider,
                model=self.model,
                pipeline="agentic" if agent_meta else "vanilla",
                mode=mode.value,
                rerank=self.inner.settings.rerank.mode,
                guardrails_enabled=True,
                policy_version=self.policy.version,
                ner=self.settings.guardrails.ner,
                input_scan=ScanSummary(input_verdict.applied, input_verdict.blocked),
                output_scan=ScanSummary(output_verdict.applied, output_verdict.blocked),
                retrieved_flagged_chunk_ids=tuple(retrieved_flagged_chunk_ids),
                chunk_ids=tuple(item.chunk.chunk_id for item in final_answer.context),
                input_tokens=final_answer.usage.input_tokens,
                output_tokens=final_answer.usage.output_tokens,
                cost_usd=final_answer.usage.cost_usd,
                latency_s=latency_timings,
                refusal=final_answer.refusal,
                refusal_reason=final_answer.refusal_reason,
                answer_sha256=answer_sha256,
            )

            audit_path = (
                self.audit_writer.write(audit_record)
                if self.audit_writer else None
            )

            if self.metrics is not None:
                try:
                    stages = {
                        key: value
                        for key, value in latency_timings.items()
                        if key != "total"
                    }

                    metric = RequestMetric(
                        request_id=request_id,
                        ts=ts,
                        source=self.source,
                        provider=self.provider,
                        model=self.model,
                        pipeline="agentic" if agent_meta else "vanilla",
                        mode=mode.value,
                        rerank=self.inner.settings.rerank.mode,
                        input_tokens=final_answer.usage.input_tokens,
                        output_tokens=final_answer.usage.output_tokens,
                        cost_usd=final_answer.usage.cost_usd,
                        latency_s=latency_timings["total"],
                        stages=stages,
                        refusal=final_answer.refusal,
                        refusal_reason=final_answer.refusal_reason,
                    )
                    self.metrics.record(metric)
                except Exception as exc:
                    print(f"metrics record failed: {exc}", file=sys.stderr)

            root_span.set_attribute("rag.refusal", final_answer.refusal)

            if final_answer.refusal_reason is not None:
                root_span.set_attribute(
                    "rag.refusal_reason", final_answer.refusal_reason
                )

            set_usage_attributes(root_span, final_answer.usage)
            root_span.set_attribute(
                "guardrails.retrieved_flagged_count",
                len(retrieved_flagged_chunk_ids),
            )

            return GuardedResult(
                answer=final_answer,
                agent=agent_out,
                request_id=request_id,
                input_verdict=input_verdict,
                output_verdict=output_verdict,
                retrieved_flagged_chunk_ids=tuple(retrieved_flagged_chunk_ids),
                audit_path=audit_path,
            )

    def ask_stream(
        self, question: str, *, mode: RetrievalMode = RetrievalMode.HYBRID
    ) -> AsyncIterator[GuardedStreamEvent]:
        """Stream only the final answer after output guardrails have passed."""

        if not hasattr(self.inner, "ask_stream") or isinstance(
            self.inner, AgenticPipeline
        ):
            raise TypeError(
                "ask_stream not supported "
                "(agentic pipeline's critic gates the final answer)"
            )

        async def _stream() -> AsyncIterator[GuardedStreamEvent]:
            request_id = uuid.uuid4().hex
            ts = datetime.now(UTC).isoformat()
            query_sha256 = sha256_hex(question)
            raw_query = question if self.settings.guardrails.log_raw_query else None

            with tracer().start_as_current_span("rag.request") as root_span:
                root_span.set_attribute("rag.request_id", request_id)
                root_span.set_attribute("rag.provider", self.provider)
                root_span.set_attribute("rag.model", self.model)
                root_span.set_attribute("rag.pipeline", "vanilla")
                root_span.set_attribute("rag.mode", mode.value)
                root_span.set_attribute("rag.rerank", self.inner.settings.rerank.mode)

                t_in_start = time.perf_counter()

                # INPUT: Scan PII, injection, and secrets.
                with tracer().start_as_current_span("guardrails.input") as input_span:
                    input_detections = (
                        self.pii.scan(question)
                        + self.injection.scan(question)
                        + self.secrets.scan(question)
                    )

                    input_verdict = apply_policy(
                        self.policy, question, input_detections, direction="input"
                    )

                    input_redactions = sum(
                        1 for item in input_verdict.applied
                        if item.action.value == "redact"
                    )

                    input_span.set_attribute(
                        "guardrails.detections", len(input_detections)
                    )
                    input_span.set_attribute(
                        "guardrails.blocked", input_verdict.blocked
                    )
                    input_span.set_attribute(
                        "guardrails.redactions", input_redactions
                    )

                elapsed_in = time.perf_counter() - t_in_start

                # If input blocked, return a terminal refusal.
                if input_verdict.blocked:
                    reason = RefusalReason.INPUT_PII

                    for item in input_verdict.applied:
                        if item.detection.detector == "injection":
                            reason = RefusalReason.INPUT_INJECTION
                            break

                    text = render_refusal(
                        self.policy, reason, input_verdict.applied
                    )

                    answer = Answer(
                        text=text,
                        citations=[],
                        context=[],
                        usage=Usage.zero(),
                        timings=[StageTiming("guardrails_in", elapsed_in)],
                        refusal=True,
                        invalid_citations=[],
                        refusal_reason=reason.value,
                    )

                    audit_record = AuditRecord(
                        request_id=request_id,
                        ts=ts,
                        query_sha256=query_sha256,
                        raw_query=raw_query,
                        provider=self.provider,
                        model=self.model,
                        pipeline="vanilla",
                        mode=mode.value,
                        rerank=self.inner.settings.rerank.mode,
                        guardrails_enabled=True,
                        policy_version=self.policy.version,
                        ner=self.settings.guardrails.ner,
                        input_scan=ScanSummary(
                            input_verdict.applied, input_verdict.blocked
                        ),
                        output_scan=None,
                        retrieved_flagged_chunk_ids=(),
                        chunk_ids=(),
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=None,
                        latency_s={
                            "guardrails_in": elapsed_in,
                            "total": elapsed_in,
                        },
                        refusal=True,
                        refusal_reason=reason.value,
                        answer_sha256=None,
                    )

                    audit_path = (
                        self.audit_writer.write(audit_record)
                        if self.audit_writer else None
                    )

                    if self.metrics is not None:
                        try:
                            metric = RequestMetric(
                                request_id=request_id,
                                ts=ts,
                                source=self.source,
                                provider=self.provider,
                                model=self.model,
                                pipeline="vanilla",
                                mode=mode.value,
                                rerank=self.inner.settings.rerank.mode,
                                input_tokens=0,
                                output_tokens=0,
                                cost_usd=None,
                                latency_s=elapsed_in,
                                stages={"guardrails_in": elapsed_in},
                                refusal=True,
                                refusal_reason=reason.value,
                            )
                            self.metrics.record(metric)
                        except Exception as exc:
                            print(
                                f"metrics record failed: {exc}",
                                file=sys.stderr,
                            )

                    root_span.set_attribute("rag.refusal", True)
                    root_span.set_attribute("rag.refusal_reason", reason.value)
                    root_span.set_attribute(
                        "guardrails.retrieved_flagged_count", 0
                    )

                    yield GuardedStreamEvent(
                        result=GuardedResult(
                            answer=answer,
                            agent=None,
                            request_id=request_id,
                            input_verdict=input_verdict,
                            output_verdict=None,
                            retrieved_flagged_chunk_ids=(),
                            audit_path=audit_path,
                        )
                    )
                    return

                # PIPELINE: Buffer inner deltas. Never expose raw deltas.
                t_out_start = time.perf_counter()
                final_answer: Answer | None = None

                async for event in cast(
                    RAGPipeline, self.inner
                ).ask_stream(input_verdict.text, mode=mode):

                    if event.answer is not None:
                        final_answer = event.answer

                if final_answer is None:
                    return

                # RETRIEVED: Inspect retrieved content.
                retrieved_flagged_chunk_ids: list[str] = []

                for scored in final_answer.context:
                    chunk_text = scored.chunk.text

                    retrieved_detections = (
                        self.injection.scan(chunk_text)
                        + self.secrets.scan(chunk_text)
                    )

                    if retrieved_detections:
                        apply_policy(
                            self.policy,
                            chunk_text,
                            retrieved_detections,
                            direction="retrieved",
                        )
                        retrieved_flagged_chunk_ids.append(
                            scored.chunk.chunk_id
                        )

                # OUTPUT: Scan complete final answer before exposing any text.
                with tracer().start_as_current_span(
                    "guardrails.output"
                ) as output_span:
                    output_detections = (
                        self.pii.scan(final_answer.text)
                        + self.secrets.scan(final_answer.text)
                    )

                    output_verdict = apply_policy(
                        self.policy,
                        final_answer.text,
                        output_detections,
                        direction="output",
                    )

                    output_redactions = sum(
                        1 for item in output_verdict.applied
                        if item.action.value == "redact"
                    )

                    output_span.set_attribute(
                        "guardrails.detections", len(output_detections)
                    )
                    output_span.set_attribute(
                        "guardrails.blocked", output_verdict.blocked
                    )
                    output_span.set_attribute(
                        "guardrails.redactions", output_redactions
                    )

                elapsed_out = time.perf_counter() - t_out_start

                # Apply output policy.
                if output_verdict.blocked:
                    final_text = render_refusal(
                        self.policy,
                        RefusalReason.OUTPUT_PII,
                        output_verdict.applied,
                    )
                    refusal = True
                    refusal_reason: str | None = RefusalReason.OUTPUT_PII.value
                    final_citations: list[CitedChunk] = []
                else:
                    final_text = output_verdict.text
                    refusal = final_answer.refusal
                    refusal_reason = (
                        RefusalReason.OUT_OF_CORPUS.value
                        if final_answer.refusal
                        else None
                    )
                    final_citations = final_answer.citations

                processed_answer = dataclasses.replace(
                    final_answer,
                    text=final_text,
                    refusal=refusal,
                    refusal_reason=refusal_reason,
                    citations=final_citations,
                    timings=[
                        *final_answer.timings,
                        StageTiming("guardrails_in", elapsed_in),
                        StageTiming("guardrails_out", elapsed_out),
                    ],
                )

                # AUDIT.
                answer_sha256 = (
                    sha256_hex(processed_answer.text)
                    if processed_answer.text
                    else None
                )

                latency_timings: dict[str, float] = {
                    timing.stage: timing.seconds
                    for timing in processed_answer.timings
                }
                latency_timings["total"] = sum(
                    timing.seconds for timing in processed_answer.timings
                )

                audit_record = AuditRecord(
                    request_id=request_id,
                    ts=ts,
                    query_sha256=query_sha256,
                    raw_query=raw_query,
                    provider=self.provider,
                    model=self.model,
                    pipeline="vanilla",
                    mode=mode.value,
                    rerank=self.inner.settings.rerank.mode,
                    guardrails_enabled=True,
                    policy_version=self.policy.version,
                    ner=self.settings.guardrails.ner,
                    input_scan=ScanSummary(
                        input_verdict.applied, input_verdict.blocked
                    ),
                    output_scan=ScanSummary(
                        output_verdict.applied, output_verdict.blocked
                    ),
                    retrieved_flagged_chunk_ids=tuple(
                        retrieved_flagged_chunk_ids
                    ),
                    chunk_ids=tuple(
                        item.chunk.chunk_id
                        for item in processed_answer.context
                    ),
                    input_tokens=processed_answer.usage.input_tokens,
                    output_tokens=processed_answer.usage.output_tokens,
                    cost_usd=processed_answer.usage.cost_usd,
                    latency_s=latency_timings,
                    refusal=processed_answer.refusal,
                    refusal_reason=processed_answer.refusal_reason,
                    answer_sha256=answer_sha256,
                )

                audit_path = (
                    self.audit_writer.write(audit_record)
                    if self.audit_writer else None
                )

                if self.metrics is not None:
                    try:
                        stages = {
                            key: value
                            for key, value in latency_timings.items()
                            if key != "total"
                        }

                        metric = RequestMetric(
                            request_id=request_id,
                            ts=ts,
                            source=self.source,
                            provider=self.provider,
                            model=self.model,
                            pipeline="vanilla",
                            mode=mode.value,
                            rerank=self.inner.settings.rerank.mode,
                            input_tokens=processed_answer.usage.input_tokens,
                            output_tokens=processed_answer.usage.output_tokens,
                            cost_usd=processed_answer.usage.cost_usd,
                            latency_s=latency_timings["total"],
                            stages=stages,
                            refusal=processed_answer.refusal,
                            refusal_reason=processed_answer.refusal_reason,
                        )
                        self.metrics.record(metric)
                    except Exception as exc:
                        print(
                            f"metrics record failed: {exc}",
                            file=sys.stderr,
                        )

                root_span.set_attribute(
                    "rag.refusal", processed_answer.refusal
                )

                if processed_answer.refusal_reason is not None:
                    root_span.set_attribute(
                        "rag.refusal_reason",
                        processed_answer.refusal_reason,
                    )

                set_usage_attributes(root_span, processed_answer.usage)

                root_span.set_attribute(
                    "guardrails.retrieved_flagged_count",
                    len(retrieved_flagged_chunk_ids),
                )

                # Emit only the security-processed answer.
                # Never emit the original inner stream deltas.
                if processed_answer.text:
                    yield GuardedStreamEvent(
                        delta=processed_answer.text
                    )

                yield GuardedStreamEvent(
                    result=GuardedResult(
                        answer=processed_answer,
                        agent=None,
                        request_id=request_id,
                        input_verdict=input_verdict,
                        output_verdict=output_verdict,
                        retrieved_flagged_chunk_ids=tuple(
                            retrieved_flagged_chunk_ids
                        ),
                        audit_path=audit_path,
                    )
                )

        return _stream()


