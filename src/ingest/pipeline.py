"""End-to-end local ingest: read document_list.json → extract → chunk → embed → store in FAISS.

PDFs live on the compute instance disk under `documents_dir`. The FAISS index and
its metadata JSONL live under `index_dir`. No Azure storage writes, no Azure AI
Search — only Azure OpenAI (for the embedding calls).

Re-runs are incremental by doc_id: any chunks for a doc_id already in the index
are dropped and replaced with the freshly-extracted ones, so you can add new PDFs
or re-ingest a changed one without starting over.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

from faiss_store import FaissStore
from ingest.chunk import build_chunks
from ingest.download import ensure_local_pdf
from ingest.extract import extract_pdf

BATCH = 16


def run_ingest(
    document_list_path: Path,
    documents_dir: Path,
    index_dir: Path,
    openai_endpoint: str,
    embedding_deployment: str,
    embedding_dim: int,
) -> dict[str, Any]:
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    openai_client = AzureOpenAI(
        azure_endpoint=openai_endpoint,
        azure_ad_token_provider=token_provider,
        api_version="2024-10-21",
    )

    store = FaissStore(index_dir=index_dir, dim=embedding_dim)
    store.load()

    manifest = json.loads(document_list_path.read_text())
    stats: dict[str, Any] = {
        "documents": 0,
        "chunks_added": 0,
        "chunks_replaced": 0,
        "warnings": [],
    }

    for idx, entry in enumerate(manifest, 1):
        doc_id = entry["doc_id"]
        print(f"[{idx}/{len(manifest)}] {doc_id}", flush=True)
        file_path = ensure_local_pdf(entry, documents_dir)

        print(f"  extracting {file_path.name}", flush=True)
        extracted = extract_pdf(file_path)
        for w in extracted.warnings:
            stats["warnings"].append(f"{doc_id}: {w}")
            print(f"  WARN {w}", flush=True)

        doc_meta = {**entry, "source_url": entry.get("url") or file_path.name}
        chunks = list(build_chunks(doc_meta, extracted))
        if not chunks:
            stats["warnings"].append(f"{doc_id}: produced 0 chunks")
            print("  WARN no chunks produced, skipping", flush=True)
            continue

        removed = store.remove_doc(doc_id)
        if removed:
            stats["chunks_replaced"] += removed
            print(f"  replacing {removed} existing chunks", flush=True)

        texts = [c["content"] for c in chunks]
        embeddings = _embed_batch(openai_client, embedding_deployment, texts)
        store.add(chunks, embeddings)

        stats["documents"] += 1
        stats["chunks_added"] += len(chunks)
        print(f"  indexed {len(chunks)} chunks", flush=True)

    store.save()
    print(f"\nFAISS store saved to {index_dir} ({store.size()} total chunks)", flush=True)
    return stats


def _embed_batch(client: AzureOpenAI, deployment: str, texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        resp = client.embeddings.create(model=deployment, input=texts[i : i + BATCH])
        out.extend(item.embedding for item in resp.data)
    return out
