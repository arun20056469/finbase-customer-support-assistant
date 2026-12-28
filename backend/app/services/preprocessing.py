"""Clean extracted PDF text while preserving financial figures, headings and clauses."""

from __future__ import annotations

import re

# The PDFs render the rupee glyph using a font that extracts as capital "I".
# Only replace when directly followed by a digit, e.g. I1,000 -> ₹1,000.
RUPEE_GLYPH_RE = re.compile(r"(?<![A-Za-z0-9])I(?=\d[\d,]*(?:\.\d+)?%?)")

TOC_LINE_RE = re.compile(r"^\s*•\s*\[Section\s+\d+:")
NOISE_RE = re.compile(
    r"(Consider using the pymupdf_layout package.*|"
    r"^\s*FinBase\s+[A-Za-z0-9\s&/,-]+Master\s+(?:Guidelines|Policy|Manual)\s*$|"
    r"^\s*Page\s+\d+\s+of\s+\d+\s*$|"
    r"^\s*\d{1,2}\s*$|"
    r"^\s*Table of Contents\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
HEADING_RE = re.compile(r"^(?:Section\s+\d+:|Q\d{3}:|Clause\s+[A-Z]+-|\d+\.\d+\s)")
BOLD_MARKER_RE = re.compile(r"\*\*")


def repair_rupee_symbols(text: str) -> str:
    return RUPEE_GLYPH_RE.sub("₹", text)


def _join_broken_lines(text: str) -> str:
    """Join soft line wraps inside paragraphs, keeping headings and bullets distinct."""
    lines = text.splitlines()
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            out.append("")
            continue
        is_structural = (
            HEADING_RE.match(line)
            or line.startswith(("•", "-", "*", "Table row —", "[Reference", "Document Code:", "Effective Date:"))
            or (out and HEADING_RE.match(out[-1]))
        )
        if out and out[-1] and not is_structural:
            prev = out[-1]
            prev_ends = prev[-1] in ".!?:;:)"
            if not prev_ends and not line.startswith("•"):
                out[-1] = prev + " " + line
                continue
        out.append(line)
    return "\n".join(out)


def clean_text(text: str) -> str:
    text = repair_rupee_symbols(text)
    text = BOLD_MARKER_RE.sub("", text)
    text = "\n".join(
        line for line in text.splitlines()
        if not TOC_LINE_RE.match(line) and not NOISE_RE.search(line.strip())
    )
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = _join_broken_lines(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
