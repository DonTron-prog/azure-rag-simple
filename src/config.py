"""Runtime config, pulled from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Config:
    openai_endpoint: str
    chat_deployment: str
    embedding_deployment: str
    embedding_dim: int
    index_dir: Path


@lru_cache(maxsize=1)
def get_config() -> Config:
    return Config(
        openai_endpoint=_req("OPENAI_ENDPOINT"),
        chat_deployment=os.environ.get("CHAT_DEPLOYMENT", "gpt-4o"),
        embedding_deployment=os.environ.get("EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
        embedding_dim=int(os.environ.get("EMBEDDING_DIM", "3072")),
        index_dir=Path(os.environ.get("INDEX_DIR", "data/index")),
    )


def _req(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"missing required env var: {name}")
    return v
