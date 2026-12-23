"""Session-scoped, memory-only PDF retrieval."""

from __future__ import annotations

import re
import uuid
from collections import Counter

import fitz
import numpy as np

from agentic_rag.ingest.chunk import chunk_sections
from agentic_rag.ingest.extract import Section
from agentic_rag.providers.base import EmbeddingProvider
from agentic_rag.retrieval.base import ChunkRecord, RetrievalMode, ScoredChunk
from agentic_rag.retrieval.embed import doc_prefix, query_prefix

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 500


class TemporaryPDFRetriever:
    """A single uploaded PDF represented only by in-process memory."""

    def __init__(self, records: list[ChunkRecord], vectors: np.ndarray, model: str,
                 embedder: EmbeddingProvider) -> None:
        self.records = records
        self.vectors = vectors.astype(np.float32)
        self.model = model
        self.embedder = embedder
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors = np.divide(self.vectors, norms, out=self.vectors.copy(), where=norms > 0)

    async def retrieve(self, query: str, *, mode: RetrievalMode = RetrievalMode.HYBRID,
                       top_k: int = 10) -> list[ScoredChunk]:
        dense: list[ScoredChunk] = []
        if mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
            result = await self.embedder.embed_batch(
                [query_prefix(self.model) + query], model=self.model
            )
            vector = np.asarray(result.vectors[0], dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if norm:
                vector = vector / norm
            scores = self.vectors @ vector
            order = np.argsort(-scores)[:top_k if mode == RetrievalMode.DENSE else max(top_k * 5, 20)]
            dense = [ScoredChunk(self.records[int(i)], float(scores[int(i)]), rank,
                                 {"dense": float(scores[int(i)])})
                     for rank, i in enumerate(order, 1)]

        sparse: list[ScoredChunk] = []
        if mode in (RetrievalMode.BM25, RetrievalMode.HYBRID):
            terms = re.findall(r"[a-z0-9]+", query.lower())
            scored = []
            for record in self.records:
                words = re.findall(r"[a-z0-9]+", (record.heading + " " + record.text).lower())
                counts = Counter(words)
                score = sum(counts[t] for t in terms)
                if score:
                    scored.append((record, float(score)))
            scored.sort(key=lambda item: item[1], reverse=True)
            sparse = [ScoredChunk(record, score, rank, {"bm25": score})
                      for rank, (record, score) in enumerate(scored[:top_k if mode == RetrievalMode.BM25 else max(top_k * 5, 20)], 1)]

        if mode == RetrievalMode.DENSE:
            return dense[:top_k]
        if mode == RetrievalMode.BM25:
            return sparse[:top_k]

        fused: dict[str, tuple[ChunkRecord, float, dict[str, float]]] = {}
        for source in (sparse, dense):
            for item in source:
                current = fused.get(item.chunk.chunk_id, (item.chunk, 0.0, {}))
                scores = dict(current[2])
                scores.update(item.source_scores)
                fused[item.chunk.chunk_id] = (item.chunk, current[1] + 1.0 / (60 + item.rank), scores)
        ranked = sorted(fused.values(), key=lambda item: item[1], reverse=True)[:top_k]
        return [ScoredChunk(chunk, score, rank, sources)
                for rank, (chunk, score, sources) in enumerate(ranked, 1)]


def _extract_page_heading(page: fitz.Page, page_number: int) -> str:
    """Find a likely page heading from font emphasis; fall back to a page label."""
    lines: list[tuple[str, float, bool]] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
            line_text = " ".join(span["text"].strip() for span in spans).strip()
            if not line_text:
                continue
            font_size = max((float(span.get("size", 0)) for span in spans), default=0.0)
            is_bold = any(bool(int(span.get("flags", 0)) & 16) for span in spans)
            lines.append((line_text, font_size, is_bold))

    if not lines:
        return f"Page {page_number}"

    sizes = sorted(size for _, size, _ in lines if size > 0)
    median_size = sizes[len(sizes) // 2] if sizes else 0.0
    for line_text, font_size, is_bold in lines:
        if is_bold or (median_size and font_size >= median_size * 1.2):
            return line_text[:120]

    return f"Page {page_number}"


async def build_temporary_pdf(pdf_bytes: bytes, filename: str, *, embedder: EmbeddingProvider,
                              embedding_model: str, target_tokens: int,
                              overlap_tokens: int) -> tuple[str, TemporaryPDFRetriever, int]:
    if not pdf_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the 5 MB upload limit.")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Could not open the uploaded PDF.") from exc

    try:
        if document.page_count > MAX_PDF_PAGES:
            raise ValueError("PDF exceeds the 500-page limit.")
        sections = []
        page_count = document.page_count
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue

            heading = _extract_page_heading(page, page_number)
            section_id = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")[:48]
            if not section_id:
                section_id = f"page-{page_number}"
            sections.append(Section(
                section_id=section_id,
                section_path=f"{filename} > {heading}",
                heading=heading,
                page_start=page_number - 1,
                page_end=page_number - 1,
                text=text,
            ))
    finally:
        document.close()

    if not sections or sum(len(section.text) for section in sections) < 40:
        raise ValueError("No usable text found. Scanned/image-only PDFs are not supported.")

    document_id = str(uuid.uuid4())
    chunks = chunk_sections(document_id, sections, target_tokens=target_tokens,
                            overlap_tokens=overlap_tokens)
    records = [ChunkRecord(
        chunk_id=c.chunk_id, doc_id=c.doc_id, section_id=c.section_id,
        section_ids=c.section_ids, section_path=c.section_path, heading=c.heading,
        page_start=c.page_start, page_end=c.page_end, token_count=c.token_count, text=c.text,
    ) for c in chunks]
    texts = [doc_prefix(embedding_model) + r.heading + "\n" + r.text for r in records]
    embedded = await embedder.embed_batch(texts, model=embedding_model)
    vectors = np.asarray(embedded.vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(records):
        raise RuntimeError("Embedding provider returned an invalid vector matrix.")
    return document_id, TemporaryPDFRetriever(records, vectors, embedding_model, embedder), page_count
