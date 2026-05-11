"""Fetch a source PDF from a URL if it isn't already on disk.

Lets `document_list.json` entries carry a `url` field — the ingest pipeline will
download any missing files into `documents_dir` before extraction. Re-runs skip
already-downloaded files unless `force=True`.
"""
from __future__ import annotations

from pathlib import Path

import httpx

DEFAULT_TIMEOUT = 60.0


def ensure_local_pdf(
    entry: dict,
    documents_dir: Path,
    force: bool = False,
) -> Path:
    """Return the local path for the PDF described by `entry`, downloading if needed.

    Entry keys honoured:
      - `file`  (optional) — filename under `documents_dir`. Defaults to `<doc_id>.pdf`.
      - `url`   (optional) — remote URL to download from if the file is missing.

    Raises FileNotFoundError if the file is missing and no `url` is provided.
    """
    doc_id = entry["doc_id"]
    filename = entry.get("file") or f"{doc_id}.pdf"
    local_path = documents_dir / filename

    if local_path.exists() and not force:
        return local_path

    url = entry.get("url")
    if not url:
        raise FileNotFoundError(
            f"{local_path} not found and no `url` set for doc_id={doc_id}. "
            "Either drop the PDF into the folder or add a `url` to the entry."
        )

    documents_dir.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}", flush=True)
    with httpx.Client(follow_redirects=True, timeout=DEFAULT_TIMEOUT) as http:
        resp = http.get(url)
        resp.raise_for_status()
        local_path.write_bytes(resp.content)
    return local_path
