# azure-rag-simple

A minimal RAG demo built to verify a 3-tool agent against your own PDFs — using
**Azure OpenAI** for embeddings + chat and a **local FAISS index** for
retrieval. No Azure AI Search, no storage accounts, no RBAC beyond access to
Azure OpenAI.

## What you get

- **Three retrieval tools** the agent can call per question:
  - `semantic_search` — cosine-similarity vector search (FAISS, top-k)
  - `exhaustive_find` — complete list of documents mentioning a term
  - `filter_by_metadata` — filter by doc_type and date
- **Local ingest** (pdfplumber + pypdf): chunk, embed, write to FAISS
- **Local chat CLI** using Azure OpenAI function calling

## Setup paths

Pick whichever matches your environment:

- **[`MANUAL_SETUP.md`](MANUAL_SETUP.md)** — provision Azure OpenAI in the
  portal, run everything locally.
- **[`AZURE_ML_SETUP.md`](AZURE_ML_SETUP.md)** — run everything from an Azure
  ML compute instance in the browser. No Python, CLI, or Git on your laptop.

Both end at the same place: a `.env`, a FAISS index on disk, and a working
chat CLI.

## Prepare documents

Create `data/document_list.json` — one entry per document. Each entry can
supply the PDF two ways:

- **Local file:** put the PDF in `data/documents/` and reference it by `file`.
- **Remote URL:** set `url` — ingest will download it to `data/documents/` on
  first run (cached thereafter).

```json
[
  {
    "doc_id": "policy-2024-leave",
    "doc_type": "Policy",
    "title": "Company Leave Policy 2024",
    "date": "2024-02-01",
    "file": "policy-2024-leave.pdf"
  },
  {
    "doc_id": "ac-25-7d",
    "doc_type": "AdvisoryCircular",
    "title": "AC 25-7D — Flight Test Guide for Transport Category Airplanes",
    "date": "2018-05-04",
    "url": "https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_25-7D.pdf"
  }
]
```

`doc_type` is free-form — use whatever taxonomy makes sense (Policy, Contract,
Handbook, Report, etc.). The agent uses it for `filter_by_metadata` and the
optional-filter arguments on the other tools.

A ready-to-use sample of 31 public FAA documents ships at
`data/document_list.faa_sample.json`. Copy it to `document_list.json`
(`cp data/document_list.faa_sample.json data/document_list.json`) to test
end-to-end without providing your own PDFs.

## Run

```bash
pip install -e .
python scripts/ingest.py    # downloads PDFs, chunks, embeds, writes FAISS
python scripts/chat.py      # interactive agent
```

Re-running ingest after adding or changing PDFs is incremental — each doc_id's
old chunks are removed and replaced with the new ones.

## Project layout

```
azure_rag_simple/
├── data/
│   ├── documents/              # your PDFs live here (downloaded or placed)
│   ├── document_list.json      # you create this; lists doc_id + metadata
│   └── index/                  # FAISS index + metadata.jsonl (created by ingest)
├── scripts/
│   ├── ingest.py
│   └── chat.py
└── src/
    ├── config.py
    ├── faiss_store.py          # FAISS + metadata, backs all 3 tools
    ├── agent/
    │   ├── agent.py            # Azure OpenAI chat + function calling
    │   └── tools.py            # 3 retrieval tools, FaissStore-backed
    └── ingest/
        ├── download.py         # fetch from `url` if missing
        ├── extract.py          # pdfplumber + pypdf fallback
        ├── chunk.py            # tiktoken-based chunking
        └── pipeline.py         # download → extract → chunk → embed → FAISS
```

## What persists where

- `data/documents/*.pdf` — downloaded PDFs (can be regenerated from `url`).
- `data/index/vectors.faiss` — the FAISS index.
- `data/index/metadata.jsonl` — one chunk per line, position N ↔ vector N.

On an Azure ML compute instance, put the whole project under
`~/cloudfiles/code/Users/<you>/` so these files survive stop/start.

## Tear-down

Nothing to tear down — there's no provisioned infrastructure. If you created
an Azure OpenAI resource just for this, delete it from the portal.
