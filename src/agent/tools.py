"""The three retrieval tools exposed to the agent, backed by a local FAISS store.

Same JSON contract as the AI Search version: `{"results": [...], "count": int,
"truncated": bool}`. The agent code is unchanged — only the storage backend moved.
"""
from __future__ import annotations

import json
from typing import Any

from openai import AzureOpenAI

from faiss_store import FaissStore


class RetrievalTools:
    def __init__(self, store: FaissStore, openai_client: AzureOpenAI, embedding_deployment: str) -> None:
        self.store = store
        self.openai_client = openai_client
        self.embedding_deployment = embedding_deployment

    def semantic_search(self, query: str, doc_type: str | None = None, top: int = 8) -> dict[str, Any]:
        """Cosine similarity over FAISS. Best for conceptual questions."""
        resp = self.openai_client.embeddings.create(model=self.embedding_deployment, input=[query])
        vec = resp.data[0].embedding
        hits = self.store.semantic_search(vec, top=top, doc_type=doc_type)
        results = [_format_chunk(h) for h in hits]
        return {"results": results, "count": len(results), "truncated": False}

    def exhaustive_find(
        self, term: str, doc_type: str | None = None, max_docs: int = 200
    ) -> dict[str, Any]:
        """Return every document mentioning `term`, deduplicated by doc_id."""
        results = self.store.exhaustive_find(term, doc_type=doc_type, max_docs=max_docs)
        return {"results": results, "count": len(results), "truncated": len(results) >= max_docs}

    def filter_by_metadata(
        self,
        doc_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        max_docs: int = 200,
    ) -> dict[str, Any]:
        """Return documents matching structured filters. No text ranking."""
        results = self.store.filter_by_metadata(
            doc_type=doc_type, date_from=date_from, date_to=date_to, max_docs=max_docs
        )
        return {"results": results, "count": len(results), "truncated": len(results) >= max_docs}


def _format_chunk(m: dict[str, Any]) -> dict[str, Any]:
    content = m.get("content") or ""
    return {
        "chunk_id": m.get("id"),
        "doc_id": m.get("doc_id"),
        "doc_type": m.get("doc_type"),
        "title": m.get("title"),
        "section": m.get("section"),
        "page": m.get("page"),
        "content_type": m.get("content_type"),
        "source_url": m.get("source_url"),
        "snippet": content[:500] + ("…" if len(content) > 500 else ""),
        "score": m.get("score"),
    }


# Function-tool schemas the agent sees. `doc_type` is free-form — the client
# provides their own taxonomy in document_list.json (Policy, Contract, etc.).
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Cosine-similarity vector search over the embedded corpus. "
                "Use for conceptual questions where the user asks *about* a topic and wants the best matching passages. "
                "Example: 'What is our parental leave policy?'"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language question or search phrase."},
                    "doc_type": {
                        "type": "string",
                        "description": "Optional. Restrict to one document type from the corpus (e.g. 'Policy', 'Handbook', 'Contract').",
                    },
                    "top": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exhaustive_find",
            "description": (
                "Return *every* document mentioning a term, deduplicated by document. "
                "Use when the user asks for a complete list rather than a ranked selection — verbs like 'list all', 'which documents', 'every'. "
                "Example: 'List every contract mentioning Net 30 payment terms.'"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "description": "Exact keyword or phrase to find."},
                    "doc_type": {"type": "string", "description": "Optional doc_type filter."},
                    "max_docs": {"type": "integer", "default": 200, "minimum": 1, "maximum": 500},
                },
                "required": ["term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_by_metadata",
            "description": (
                "Return documents matching structured filters (document type, date range). No text ranking. "
                "Use when the user asks for documents by attribute rather than content. "
                "Example: 'Show me all policies published since 2023.'"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_type": {"type": "string", "description": "Optional doc_type filter."},
                    "date_from": {"type": "string", "description": "ISO date, inclusive, e.g. 2023-01-01"},
                    "date_to": {"type": "string", "description": "ISO date, inclusive, e.g. 2024-12-31"},
                    "max_docs": {"type": "integer", "default": 200, "minimum": 1, "maximum": 500},
                },
            },
        },
    },
]


def dispatch(tools: RetrievalTools, name: str, arguments: dict[str, Any] | str) -> str:
    """Run the named tool and return a JSON-serialisable string result."""
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    fn = getattr(tools, name, None)
    if fn is None:
        raise ValueError(f"unknown tool: {name}")
    return json.dumps(fn(**arguments))
