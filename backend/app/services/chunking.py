"""Section-aware chunking with traceable source metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.document_loader import DocumentPage, LoadedDocument
from app.services.preprocessing import clean_text

SECTION_HEADING_RE = re.compile(r"^(Section\s+\d+:\s*.+)$")
FAQ_HEADING_RE = re.compile(r"^(Q\d{3}:\s*.+)$")
CLAUSE_RE = re.compile(r"(?:Clause\s+([A-Z]+-[A-Z]+-\d+)|\[Reference Policy Section:\s*(Clause\s+[A-Z]+-[A-Z]+-\d+)\])")
FAQ_ID_RE = re.compile(r"^(Q\d{3}):")


@dataclass
class Chunk:
    text: str
    metadata: dict[str, object] = field(default_factory=dict)
    chunk_id: str = ""


def _split_sections(cleaned_text: str) -> list[tuple[str, str]]:
    """Return (section_heading, body) pairs for a single PDF page."""
    sections: list[tuple[str, str]] = []
    current_heading = "Document Metadata"
    buffer: list[str] = []
    for line in cleaned_text.splitlines():
        stripped = line.strip()
        sec = SECTION_HEADING_RE.match(stripped) or FAQ_HEADING_RE.match(stripped)
        if sec:
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = sec.group(1)
            continue
        if stripped:
            buffer.append(stripped)
    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))
    return sections


def _detect_clause(text: str) -> str | None:
    m = CLAUSE_RE.search(text)
    if not m:
        return None
    return m.group(1) or m.group(2)


def build_chunks(
    documents: list[LoadedDocument],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ; ", " ", ""],
        length_function=len,
    )
    chunks: list[Chunk] = []
    seen: set[tuple[str, str]] = set()
    counter = 0

    for doc in documents:
        for page in doc.pages:
            cleaned = clean_text(page.text)
            if not cleaned:
                continue
            for heading, body in _split_sections(cleaned):
                if not body:
                    continue
                pieces = splitter.split_text(body)
                for piece in pieces:
                    piece = piece.strip()
                    if len(piece) < 40:
                        continue
                    clause = _detect_clause(piece)
                    faq_match = FAQ_ID_RE.match(heading)
                    dedup_key = (doc.source, piece, clause or "")
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    counter += 1
                    prefix = f"{heading}\n" if heading and heading not in piece else ""
                    full_text = prefix + piece
                    metadata: dict[str, object] = {
                        **{k: v for k, v in page.metadata.items() if isinstance(v, (str, int, float, bool))},
                        "section": heading,
                        "document_code": doc.document_code,
                    }
                    if clause:
                        metadata["clause"] = clause
                    if faq_match:
                        metadata["faq_id"] = faq_match.group(1)
                    chunks.append(
                        Chunk(
                            text=full_text,
                            metadata=metadata,
                            chunk_id=f"{doc.source.replace('.pdf', '')}_p{page.metadata['page']}_{counter:04d}",
                        )
                    )
    return chunks
