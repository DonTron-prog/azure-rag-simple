"""PDF text + table extraction using pdfplumber (primary) with pypdf fallback.

pdfplumber gives us per-page text plus per-page tables that we render as markdown.
pypdf is the fallback when pdfplumber returns no text — some PDFs (e.g. those with
unusual encodings or older scanned-and-re-OCR'd files) are read more reliably by pypdf.
Scanned image-only PDFs will return empty text from both; surface that as a warning
so the client can run OCR before ingestion if needed.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from pypdf import PdfReader


@dataclass
class Page:
    page: int
    text: str


@dataclass
class Table:
    page: int
    markdown: str


@dataclass
class ExtractedPdf:
    pages: list[Page] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


def extract_pdf(path: Path) -> ExtractedPdf:
    out = ExtractedPdf()
    with pdfplumber.open(path) as pdf:
        for idx, page in enumerate(pdf.pages, 1):
            text = (page.extract_text() or "").strip()
            out.pages.append(Page(page=idx, text=text))
            for raw_table in page.extract_tables() or []:
                md = _table_to_markdown(raw_table)
                if md:
                    out.tables.append(Table(page=idx, markdown=md))

    if not out.total_text.strip():
        out.warnings.append("pdfplumber returned empty text; falling back to pypdf")
        out.pages = _pypdf_pages(path)

    if not out.total_text.strip():
        out.warnings.append(
            "both pdfplumber and pypdf returned empty text — PDF is likely scanned images. "
            "Run OCR (e.g. ocrmypdf) before ingestion."
        )
    return out


def _pypdf_pages(path: Path) -> list[Page]:
    reader = PdfReader(str(path))
    return [
        Page(page=i + 1, text=(page.extract_text() or "").strip())
        for i, page in enumerate(reader.pages)
    ]


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if row]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header = rows[0]
    body = rows[1:] if len(rows) > 1 else []
    out = io.StringIO()
    out.write("| " + " | ".join(header) + " |\n")
    out.write("| " + " | ".join("---" for _ in range(width)) + " |\n")
    for row in body:
        out.write("| " + " | ".join(row) + " |\n")
    return out.getvalue()
