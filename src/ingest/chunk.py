"""Turn extracted PDF pages + tables into AI Search chunks.

Each chunk is a dict ready for the index. Text chunks are ~800 tokens with 80-token
overlap. Tables become one chunk each (content_type='table'). A lightweight regex
detects section headings so retrieved chunks carry a useful `section` value even
though we don't have Document Intelligence's structural roles.
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Iterator

import tiktoken

from ingest.extract import ExtractedPdf

ENC = tiktoken.get_encoding("cl100k_base")
MAX_TOKENS = 800
OVERLAP_TOKENS = 80
SECTION_RE = re.compile(
    r"^\s*(?:"
    r"(?:[0-9]+(?:\.[0-9]+)*\.?)\s+[A-Z][^\n]{0,120}"
    r"|(?:Section|Chapter|Article|Appendix|Part)\s+[A-Z0-9][^\n]{0,120}"
    r"|[A-Z][A-Z0-9 \-,&/]{3,120}"
    r")\s*$",
)


def build_chunks(doc_meta: dict[str, Any], extracted: ExtractedPdf) -> Iterator[dict[str, Any]]:
    doc_id = doc_meta["doc_id"]
    common = {
        "doc_id": doc_id,
        "doc_type": doc_meta.get("doc_type"),
        "title": doc_meta.get("title"),
        "date": doc_meta.get("date"),
        "source_url": doc_meta.get("source_url"),
    }

    for group in _group_paragraphs(extracted):
        for piece in _split_tokens(group["text"], MAX_TOKENS, OVERLAP_TOKENS):
            yield {
                "id": _sanitize_id(f"{doc_id}__{uuid.uuid4().hex[:12]}"),
                **common,
                "section": group["section"],
                "page": group["page"],
                "content_type": "text",
                "content": piece,
            }

    for idx, tbl in enumerate(extracted.tables):
        yield {
            "id": _sanitize_id(f"{doc_id}__table-{idx}"),
            **common,
            "section": None,
            "page": tbl.page,
            "content_type": "table",
            "content": tbl.markdown,
        }


def _group_paragraphs(extracted: ExtractedPdf) -> list[dict[str, Any]]:
    """Split each page into section-keyed groups using heading heuristics."""
    groups: list[dict[str, Any]] = []
    current = {"section": None, "page": None, "text": ""}
    for page in extracted.pages:
        if not page.text.strip():
            continue
        if current["page"] is None:
            current["page"] = page.page
        for line in page.text.splitlines():
            stripped = line.strip()
            if not stripped:
                if current["text"]:
                    current["text"] += "\n\n"
                continue
            if _looks_like_heading(stripped):
                if current["text"].strip():
                    groups.append(current)
                current = {"section": stripped[:120], "page": page.page, "text": ""}
                continue
            current["text"] += (" " if current["text"] and not current["text"].endswith("\n\n") else "") + stripped
    if current["text"].strip():
        groups.append(current)
    return groups


def _looks_like_heading(line: str) -> bool:
    if len(line) > 120:
        return False
    return bool(SECTION_RE.match(line))


def _split_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    tokens = ENC.encode(text)
    if len(tokens) <= max_tokens:
        return [text] if text.strip() else []
    out = []
    step = max_tokens - overlap
    for start in range(0, len(tokens), step):
        out.append(ENC.decode(tokens[start : start + max_tokens]))
        if start + max_tokens >= len(tokens):
            break
    return out


def _sanitize_id(raw: str) -> str:
    """AI Search keys must match [A-Za-z0-9_\\-=]+. Replace anything else with '_'."""
    return re.sub(r"[^A-Za-z0-9_\-=]", "_", raw)
