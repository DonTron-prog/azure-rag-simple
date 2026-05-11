"""Local FAISS-backed vector + metadata store.

Replaces Azure AI Search for demos where you don't have data-plane access to a
managed Search service. Two files on disk:

  index_dir/vectors.faiss    — IndexFlatIP on L2-normalised vectors (cosine sim)
  index_dir/metadata.jsonl   — one chunk per line; position N ↔ vector N

Everything runs in the Python process. All three retrieval tools (semantic,
exhaustive, metadata filter) are methods on this class. For a demo-sized corpus
(≤ ~50k chunks, ~150 MB on disk at 3072-d float32) this is plenty fast.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FaissStore:
    def __init__(self, index_dir: Path, dim: int) -> None:
        self.index_dir = Path(index_dir)
        self.dim = dim
        self.index_path = self.index_dir / "vectors.faiss"
        self.meta_path = self.index_dir / "metadata.jsonl"
        self.index: faiss.Index = faiss.IndexFlatIP(dim)
        self.metadata: list[dict[str, Any]] = []

    # ---- persistence ----------------------------------------------------------

    def load(self) -> None:
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            if self.index.d != self.dim:
                raise ValueError(
                    f"FAISS index dim {self.index.d} does not match expected {self.dim}"
                )
        if self.meta_path.exists():
            with self.meta_path.open() as f:
                self.metadata = [json.loads(line) for line in f if line.strip()]
        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                f"FAISS index has {self.index.ntotal} vectors but {len(self.metadata)} metadata rows — "
                "indexes out of sync; rebuild from scratch"
            )

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w") as f:
            for m in self.metadata:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def size(self) -> int:
        return len(self.metadata)

    def list_doc_types(self) -> list[str]:
        """Unique doc_type values present in the index, sorted."""
        return sorted({m["doc_type"] for m in self.metadata if m.get("doc_type")})

    def date_range(self) -> tuple[str | None, str | None]:
        dates = sorted(m["date"] for m in self.metadata if m.get("date"))
        if not dates:
            return None, None
        return dates[0], dates[-1]

    # ---- mutation -------------------------------------------------------------

    def add(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        arr = np.asarray(vectors, dtype=np.float32)
        faiss.normalize_L2(arr)
        self.index.add(arr)
        self.metadata.extend(chunks)

    def remove_doc(self, doc_id: str) -> int:
        """Drop all chunks belonging to `doc_id`. Returns the number removed.

        FAISS has no efficient in-place delete on IndexFlatIP, so we rebuild.
        Acceptable for demo-scale corpora; if this gets big, switch to
        IndexIDMap + remove_ids.
        """
        keep_pairs = [(i, m) for i, m in enumerate(self.metadata) if m.get("doc_id") != doc_id]
        removed = len(self.metadata) - len(keep_pairs)
        if removed == 0:
            return 0
        if keep_pairs:
            keep_indices = np.array([i for i, _ in keep_pairs], dtype=np.int64)
            kept_vecs = np.vstack(
                [self.index.reconstruct(int(i)).reshape(1, -1) for i in keep_indices]
            ).astype(np.float32)
            new_index = faiss.IndexFlatIP(self.dim)
            new_index.add(kept_vecs)
            self.index = new_index
            self.metadata = [m for _, m in keep_pairs]
        else:
            self.index = faiss.IndexFlatIP(self.dim)
            self.metadata = []
        return removed

    # ---- retrieval tools -----------------------------------------------------

    def semantic_search(
        self,
        query_vector: list[float],
        top: int = 8,
        doc_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        q = np.asarray([query_vector], dtype=np.float32)
        faiss.normalize_L2(q)
        # Over-fetch when post-filtering so we can keep returning `top` useful hits.
        search_k = min(top * 10 if doc_type else top, self.index.ntotal)
        scores, ids = self.index.search(q, search_k)
        out: list[dict[str, Any]] = []
        dt = doc_type.lower() if doc_type else None
        for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
            if idx < 0:
                continue
            m = self.metadata[idx]
            if dt and (m.get("doc_type") or "").lower() != dt:
                continue
            out.append({**m, "score": float(score)})
            if len(out) >= top:
                break
        return out

    def exhaustive_find(
        self,
        term: str,
        doc_type: str | None = None,
        max_docs: int = 200,
    ) -> list[dict[str, Any]]:
        term_lc = term.lower()
        dt = doc_type.lower() if doc_type else None
        by_doc: dict[str, dict[str, Any]] = {}
        for m in self.metadata:
            if dt and (m.get("doc_type") or "").lower() != dt:
                continue
            content = (m.get("content") or "").lower()
            if term_lc not in content:
                continue
            doc_id = m["doc_id"]
            if doc_id in by_doc:
                by_doc[doc_id]["hit_count"] += 1
                continue
            by_doc[doc_id] = {
                "doc_id": doc_id,
                "doc_type": m.get("doc_type"),
                "title": m.get("title"),
                "date": m.get("date"),
                "source_url": m.get("source_url"),
                "first_match_section": m.get("section"),
                "first_match_page": m.get("page"),
                "first_match_snippet": _snippet(m.get("content") or "", term),
                "hit_count": 1,
            }
            if len(by_doc) >= max_docs:
                break
        return list(by_doc.values())

    def filter_by_metadata(
        self,
        doc_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        max_docs: int = 200,
    ) -> list[dict[str, Any]]:
        dt = doc_type.lower() if doc_type else None
        by_doc: dict[str, dict[str, Any]] = {}
        for m in self.metadata:
            if dt and (m.get("doc_type") or "").lower() != dt:
                continue
            date = m.get("date")
            if date_from and (not date or date < date_from):
                continue
            if date_to and (not date or date > date_to):
                continue
            doc_id = m["doc_id"]
            if doc_id in by_doc:
                continue
            by_doc[doc_id] = {
                "doc_id": doc_id,
                "doc_type": m.get("doc_type"),
                "title": m.get("title"),
                "date": m.get("date"),
                "source_url": m.get("source_url"),
            }
            if len(by_doc) >= max_docs:
                break
        return sorted(by_doc.values(), key=lambda d: d.get("date") or "", reverse=True)


def _snippet(content: str, term: str, radius: int = 120) -> str:
    lc = content.lower()
    idx = lc.find(term.lower())
    if idx == -1:
        return content[: 2 * radius] + ("…" if len(content) > 2 * radius else "")
    start = max(0, idx - radius)
    end = min(len(content), idx + len(term) + radius)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(content) else ""
    return prefix + content[start:end] + suffix
