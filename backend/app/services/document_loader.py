"""Load the six FinBase PDFs with page, section and table-aware text extraction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from app.config import CATEGORY_LABELS, CATEGORY_MAP, DATA_DIR

DOC_CODE_RE = re.compile(r"Document Code:\s*([A-Z0-9-]+)")
EFFECTIVE_DATE_RE = re.compile(r"Effective Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})")


@dataclass
class DocumentPage:
    text: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    source: str
    category: str
    category_label: str
    document_code: str
    effective_date: str
    sha256: str
    pages: list[DocumentPage]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _table_to_text(table: list[list[str | None]]) -> str:
    """Convert a PDF table into explicit header-to-value statements for retrieval."""
    if not table:
        return ""
    header = [re.sub(r"\s+", " ", (c or "")).strip() for c in table[0]]
    lines: list[str] = []
    for row in table[1:]:
        cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in row]
        if not any(cells):
            continue
        pairs = []
        for idx, cell in enumerate(cells):
            if not cell:
                continue
            label = header[idx] if idx < len(header) and header[idx] else f"Column {idx + 1}"
            if cell.lower() == label.lower():
                continue
            pairs.append(f"{label}: {cell}")
        if pairs:
            lines.append("Table row — " + " ; ".join(pairs))
    return "\n".join(lines)


def _extract_page(page: pymupdf.Page) -> str:
    """Extract non-table text and structured tables without duplicating table cells."""
    table_finder = page.find_tables()
    table_rects = [pymupdf.Rect(t.bbox) for t in table_finder.tables]

    blocks = page.get_text("blocks", sort=True)
    outside: list[str] = []
    for block in blocks:
        x0, y0, x1, y1, text, *_ = block
        bbox = pymupdf.Rect(x0, y0, x1, y1)
        if any(bbox.intersects(r) for r in table_rects):
            continue
        cleaned = text.strip()
        if cleaned:
            outside.append(cleaned)

    tables = [_table_to_text(t.extract()) for t in table_finder.tables]
    parts = ["\n".join(outside)] + [t for t in tables if t]
    return "\n\n".join(p for p in parts if p)


def load_pdf(path: Path) -> LoadedDocument:
    source = path.name
    category = CATEGORY_MAP.get(source, "general")
    with pymupdf.open(path) as doc:
        first_page_text = doc[0].get_text("text")
        doc_code_match = DOC_CODE_RE.search(first_page_text)
        effective_match = EFFECTIVE_DATE_RE.search(first_page_text)
        pages = [
            DocumentPage(
                text=_extract_page(page),
                metadata={
                    "source": source,
                    "category": category,
                    "category_label": CATEGORY_LABELS.get(category, "General"),
                    "page": i + 1,
                    "document_code": doc_code_match.group(1) if doc_code_match else "",
                    "effective_date": effective_match.group(1) if effective_match else "October 1, 2026",
                },
            )
            for i, page in enumerate(doc)
        ]
    return LoadedDocument(
        source=source,
        category=category,
        category_label=CATEGORY_LABELS.get(category, "General"),
        document_code=doc_code_match.group(1) if doc_code_match else "",
        effective_date=effective_match.group(1) if effective_match else "October 1, 2026",
        sha256=file_sha256(path),
        pages=pages,
    )


def load_all_documents(data_dir: Path | None = None) -> list[LoadedDocument]:
    folder = Path(data_dir) if data_dir else DATA_DIR
    pdfs = sorted(folder.glob("sample_*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No FinBase PDF documents found in {folder}")
    return [load_pdf(p) for p in pdfs]
