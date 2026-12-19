"""In-memory PDF ingestion and incremental index updates.

Original PDF bytes are never written to disk. Only extracted, chunked text and
index metadata are persisted so uploaded knowledge survives API restarts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import fitz
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agentic_rag.ingest.chunk import chunk_sections
from agentic_rag.ingest.extract import Section
from agentic_rag.providers.base import EmbeddingProvider
from agentic_rag.retrieval.base import ChunkRecord, load_chunks
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.dense import DenseManifest
from agentic_rag.retrieval.embed import doc_prefix


MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500


class PDFIngestionError(ValueError):
    """Expected validation or extraction error for an uploaded PDF."""


async def ingest_pdf(
    pdf_bytes: bytes,
    filename: str,
    *,
    data_dir: Path,
    embedder: EmbeddingProvider,
    embedding_model: str,
    target_tokens: int,
    overlap_tokens: int,
) -> dict[str, object]:
    """Extract, chunk, embed and index one PDF without persisting its bytes."""
    if not pdf_bytes:
        raise PDFIngestionError("The uploaded file is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise PDFIngestionError("PDF exceeds the 25 MB upload limit.")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise PDFIngestionError("The uploaded file is not a valid PDF.")

    digest = hashlib.sha256(pdf_bytes).hexdigest()
    doc_id = f"upload-{digest[:16]}"
    index_dir = data_dir / "index"
    uploaded_path = data_dir / "corpus" / "uploaded_chunks.jsonl"

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFIngestionError(f"Could not open PDF: {exc}") from exc

    try:
        if document.page_count > MAX_PDF_PAGES:
            raise PDFIngestionError("PDF exceeds the 500-page limit.")

        sections = []
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                sections.append(
                    Section(
                        section_id="untitled",
                        section_path=f"{filename} > Page {page_number}",
                        heading=f"{filename} — Page {page_number}",
                        page_start=page_number - 1,
                        page_end=page_number - 1,
                        text=text,
                    )
                )
    finally:
        document.close()

    if not sections or sum(len(section.text) for section in sections) < 40:
        raise PDFIngestionError(
            "No usable text was found. Scanned/image-only PDFs are not supported yet."
        )

    chunks = chunk_sections(
        doc_id,
        sections,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )
    if not chunks:
        raise PDFIngestionError("No searchable text chunks could be created.")

    new_records = [
        ChunkRecord(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            section_id=chunk.section_id,
            section_ids=chunk.section_ids,
            section_path=chunk.section_path,
            heading=chunk.heading,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            token_count=chunk.token_count,
            text=chunk.text,
        )
        for chunk in chunks
    ]

    uploaded_path.parent.mkdir(parents=True, exist_ok=True)
    existing_uploads = load_chunks(uploaded_path) if uploaded_path.exists() else []
    if any(record.doc_id == doc_id for record in existing_uploads):
        raise PDFIngestionError("This exact PDF has already been uploaded.")

    base_path = data_dir / "corpus" / "chunks.jsonl"
    base_records = load_chunks(base_path)
    all_records = base_records + existing_uploads + new_records

    # Embed only the newly uploaded chunks; existing vectors remain untouched.
    texts = [
        doc_prefix(embedding_model) + item.heading + "\n" + item.text
        for item in new_records
    ]
    embedded = await embedder.embed_batch(texts, model=embedding_model)
    vectors = np.asarray(embedded.vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(new_records):
        raise RuntimeError("Embedding provider returned an invalid vector matrix.")

    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("Dense index is missing. Build the base index before uploading PDFs.")
    with manifest_path.open(encoding="utf-8") as handle:
        manifest_data = json.load(handle)
    if manifest_data["count"] != len(base_records) + len(existing_uploads):
        raise RuntimeError("Existing corpus chunks and dense index are out of sync.")
    if manifest_data["model"] != embedding_model:
        raise RuntimeError(
            "Configured embedding model differs from the existing index. Rebuild the base index first."
        )
    if manifest_data["dimensions"] != vectors.shape[1]:
        raise RuntimeError("Embedding dimensions do not match the existing dense index.")

    # Prepare updated dense artifacts before replacing the live index files.
    faiss_path = index_dir / "faiss.bin"
    id_map_path = index_dir / "id_map.parquet"
    dense_index = faiss.read_index(str(faiss_path))
    if dense_index.ntotal != pq.read_table(id_map_path).num_rows:
        raise RuntimeError("Existing dense index and metadata row counts do not match.")
    if dense_index.ntotal != pq.read_table(id_map_path).num_rows:
        raise RuntimeError("Existing dense index and metadata row counts do not match.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = np.divide(vectors, norms, out=vectors.copy(), where=norms > 0)
    dense_index.add(normalized)

    new_map = pa.table(
        {
            "chunk_id": [item.chunk_id for item in new_records],
            "doc_id": [item.doc_id for item in new_records],
            "section_id": [item.section_id for item in new_records],
            "section_ids": [item.section_ids for item in new_records],
            "section_path": [item.section_path for item in new_records],
            "heading": [item.heading for item in new_records],
            "page_start": [item.page_start for item in new_records],
            "page_end": [item.page_end for item in new_records],
            "token_count": [item.token_count for item in new_records],
            "text": [item.text for item in new_records],
        }
    )
    combined_map = pa.concat_tables([pq.read_table(id_map_path), new_map])
    updated_manifest = DenseManifest(
        model=manifest_data["model"],
        dimensions=manifest_data["dimensions"],
        count=len(all_records),
        fingerprint=hashlib.sha256(
            "\n".join(item.chunk_id for item in all_records).encode("utf-8")
        ).hexdigest(),
    )

    # Build replacement artifacts before publishing any new corpus state.
    bm25_path = index_dir / "bm25.db"
    replacement_bm25 = BM25Index.build(all_records, bm25_path.with_suffix(".upload.db"))
    replacement_bm25.close()

    temp_faiss = index_dir / "faiss.upload.bin"
    temp_map = index_dir / "id_map.upload.parquet"
    temp_manifest = index_dir / "manifest.upload.json"
    faiss.write_index(dense_index, str(temp_faiss))
    pq.write_table(combined_map, str(temp_map))
    with temp_manifest.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": updated_manifest.model,
                "dimensions": updated_manifest.dimensions,
                "count": updated_manifest.count,
                "fingerprint": updated_manifest.fingerprint,
            },
            handle,
            sort_keys=True,
        )
        handle.write("\n")

    temp_bm25 = bm25_path.with_suffix(".upload.db")
    temp_uploads = uploaded_path.with_suffix(".upload.jsonl")
    with temp_uploads.open("w", encoding="utf-8") as handle:
        for item in existing_uploads + new_records:
            handle.write(json.dumps(item.to_json(), ensure_ascii=False) + "\\n")

    # Publish extracted text and indexes; source PDF bytes are discarded.
    temp_uploads.replace(uploaded_path)
    temp_bm25.replace(bm25_path)
    temp_faiss.replace(faiss_path)
    temp_map.replace(id_map_path)
    temp_manifest.replace(manifest_path)

    return {
        "filename": filename,
        "doc_id": doc_id,
        "pages": len(sections),
        "chunks_added": len(new_records),
        "total_chunks": len(all_records),
    }
