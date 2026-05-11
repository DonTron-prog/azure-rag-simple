"""Interactive CLI for the 3-tool agent. Use to verify retrieval end-to-end."""
from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
env_path = ROOT / ".env"
if not env_path.exists():
    raise FileNotFoundError(f"{env_path} not found — copy .env.example to .env and fill it in")
load_dotenv(env_path, override=True)
sys.path.insert(0, str(ROOT / "src"))

from agent.agent import SimpleAgent  # noqa: E402
from config import get_config  # noqa: E402


def main() -> None:
    cfg = get_config()
    index_dir = cfg.index_dir if cfg.index_dir.is_absolute() else ROOT / cfg.index_dir
    agent = SimpleAgent(
        openai_endpoint=cfg.openai_endpoint,
        index_dir=index_dir,
        embedding_dim=cfg.embedding_dim,
        chat_deployment=cfg.chat_deployment,
        embedding_deployment=cfg.embedding_deployment,
    )
    print("azure-rag-simple chat — Ctrl-D to exit\n")
    try:
        while True:
            q = input("you> ").strip()
            if not q:
                continue
            resp = agent.ask(q)
            print("\n--- answer ---\n" + resp.answer + "\n")
            print(f"tools used: {[t['name'] for t in resp.tool_calls]}")
            print(f"cited doc_ids: {resp.cited_doc_ids}\n")
    except EOFError:
        print()


if __name__ == "__main__":
    main()
