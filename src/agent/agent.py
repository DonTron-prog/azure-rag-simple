"""Local agent that runs the three retrieval tools via Azure OpenAI function calling.

Backed by a FAISS store on disk — no Azure AI Search required.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

from agent.tools import TOOL_SCHEMAS, RetrievalTools, dispatch
from faiss_store import FaissStore

SYSTEM_PROMPT_TEMPLATE = """You are a retrieval agent over a corpus the user has uploaded. You have three tools:

- semantic_search — conceptual questions ("what", "how", "explain")
- exhaustive_find — complete-list questions ("list all", "every", "which documents mention")
- filter_by_metadata — "show me all <type>" or date-bounded queries

Corpus facts:
- Available doc_type values (use these *exactly* when passing the doc_type argument): {doc_types}
- Date range in the corpus: {date_range}

Rules:
1. Choose one tool per turn based on the question's intent. You may call tools more than once, including with narrower scoping, before answering.
2. When the user names a document category ("Advisory Circulars", "Special Conditions"), map it to the matching doc_type above and pass that exact string. Do not invent doc_type values not in the list.
3. Every factual claim in your answer must cite a document by its doc_id and include a short quoted snippet. If you don't have evidence, say so. Do not speculate.
4. Return your final answer as Markdown. End with a "Sources" section listing one bullet per unique doc_id you cited, formatted:
   - **<doc_id>** — <title>
""".strip()

MAX_TOOL_ITERATIONS = 8


@dataclass
class AgentResponse:
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    chunks_seen: list[dict[str, Any]] = field(default_factory=list)
    cited_doc_ids: list[str] = field(default_factory=list)


class SimpleAgent:
    def __init__(
        self,
        openai_endpoint: str,
        index_dir: Path,
        embedding_dim: int,
        chat_deployment: str = "gpt-4o",
        embedding_deployment: str = "text-embedding-3-large",
    ):
        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
        )
        self.client = AzureOpenAI(
            azure_endpoint=openai_endpoint,
            azure_ad_token_provider=token_provider,
            api_version="2024-10-21",
        )
        self.chat_deployment = chat_deployment

        store = FaissStore(index_dir=index_dir, dim=embedding_dim)
        store.load()
        if store.size() == 0:
            raise RuntimeError(
                f"FAISS index at {index_dir} is empty — run `python scripts/ingest.py` first"
            )
        self.tools = RetrievalTools(
            store=store, openai_client=self.client, embedding_deployment=embedding_deployment
        )
        doc_types = store.list_doc_types()
        date_min, date_max = store.date_range()
        self.system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            doc_types=(", ".join(doc_types) if doc_types else "(none)"),
            date_range=(f"{date_min} to {date_max}" if date_min else "(no dates in corpus)"),
        )

    def ask(self, question: str) -> AgentResponse:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        tool_calls_log: list[dict[str, Any]] = []
        chunks_seen: list[dict[str, Any]] = []

        for _ in range(MAX_TOOL_ITERATIONS):
            resp = self.client.chat.completions.create(
                model=self.chat_deployment,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.2,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = msg.content or ""
                return AgentResponse(
                    answer=answer,
                    tool_calls=tool_calls_log,
                    chunks_seen=chunks_seen,
                    cited_doc_ids=_extract_cited_ids(answer, chunks_seen),
                )

            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in msg.tool_calls
                ],
            })

            for call in msg.tool_calls:
                name = call.function.name
                args = call.function.arguments
                try:
                    result_json = dispatch(self.tools, name, args)
                except Exception as exc:
                    result_json = json.dumps({"error": str(exc)})
                tool_calls_log.append({"name": name, "arguments": args, "result": result_json})
                chunks_seen.extend(_chunks_from_result(result_json))
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result_json,
                })

        raise RuntimeError(f"exceeded {MAX_TOOL_ITERATIONS} tool iterations without a final answer")


def _chunks_from_result(result_json: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(result_json)
    except Exception:
        return []
    results = data.get("results")
    return results if isinstance(results, list) else []


def _extract_cited_ids(answer: str, chunks_seen: list[dict[str, Any]]) -> list[str]:
    retrieved_ids = {c.get("doc_id") for c in chunks_seen if c.get("doc_id")}
    return sorted({d for d in retrieved_ids if d and d in answer})
