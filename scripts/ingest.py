"""Run ingestion end-to-end: download PDFs if needed, extract, chunk, embed, write to FAISS.

Usage:
    python scripts/ingest.py                    # uses data/document_list.json
    python scripts/ingest.py --document-list custom.json --documents-dir mypdfs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
env_path = ROOT / ".env"
if not env_path.exists():
    raise FileNotFoundError(f"{env_path} not found — copy .env.example to .env and fill it in")
load_dotenv(env_path, override=True)
sys.path.insert(0, str(ROOT / "src"))

from config import get_config  # noqa: E402
from ingest.pipeline import run_ingest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--document-list",
        default=str(ROOT / "data" / "document_list.json"),
        help="Path to the document_list.json manifest",
    )
    ap.add_argument(
        "--documents-dir",
        default=str(ROOT / "data" / "documents"),
        help="Folder containing the PDF files listed in the manifest (downloads land here)",
    )
    args = ap.parse_args()

    cfg = get_config()
    index_dir = cfg.index_dir if cfg.index_dir.is_absolute() else ROOT / cfg.index_dir

    stats = run_ingest(
        document_list_path=Path(args.document_list),
        documents_dir=Path(args.documents_dir),
        index_dir=index_dir,
        openai_endpoint=cfg.openai_endpoint,
        embedding_deployment=cfg.embedding_deployment,
        embedding_dim=cfg.embedding_dim,
    )
    print(
        f"\ndone: {stats['documents']} documents, "
        f"{stats['chunks_added']} chunks added, {stats['chunks_replaced']} replaced"
    )
    if stats["warnings"]:
        print(f"warnings ({len(stats['warnings'])}):")
        for w in stats["warnings"]:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
