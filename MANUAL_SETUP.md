# Manual setup in the Azure portal

The only Azure resource this project needs is **Azure OpenAI** with two model
deployments. Everything else (vector store, document storage) lives locally on
your machine (or your compute instance).

---

## 1. Prerequisites

- Azure subscription with access to **Azure OpenAI** (and optionally Azure AI
  Foundry, which is where you'll deploy the models).
- Cognitive Services OpenAI User role on the Azure OpenAI resource (the minimum
  required to call chat + embeddings from code).
- Python 3.11+ locally.
- Azure CLI locally, or willingness to use device-code login inside the project
  — see `AZURE_ML_SETUP.md` for the no-local-CLI path.

Pick a region that has capacity for both `gpt-4o` and `text-embedding-3-large`.
`eastus` is a safe default.

---

## 2. Create the Azure OpenAI resource

1. Portal → **Azure OpenAI** → **+ Create**.
2. **Basics** tab:
   - Subscription + resource group: your choice (e.g. `rg-ragsimple-eastus`).
   - Region: `East US`.
   - Name: e.g. `oai-ragsimple-<unique>`.
   - Pricing tier: **Standard S0**.
3. **Network** tab: leave at defaults.
4. **Review + submit** → **Create**.
5. When deployed, open the resource and note the **Endpoint** from the overview
   page — you'll need it for `.env`.

### Deploy the two models

6. Open the OpenAI resource → **Go to Azure AI Foundry portal**.
7. In Foundry → **Deployments** → **+ Deploy model** → **Deploy base model**:
   - Model: **gpt-4o**.
   - Deployment name: exactly `gpt-4o`.
   - Model version: `2024-11-20`.
   - Deployment type: **Global Standard**.
   - Tokens per Minute Rate Limit: **50K**.
   - **Deploy**.
8. Repeat → **+ Deploy model** → **Deploy base model**:
   - Model: **text-embedding-3-large**.
   - Deployment name: exactly `text-embedding-3-large`.
   - Model version: `1`.
   - Deployment type: **Standard**.
   - Tokens per Minute Rate Limit: **50K**.
   - **Deploy**.

> Deployment names must match the values in `.env` (`CHAT_DEPLOYMENT=gpt-4o`,
> `EMBEDDING_DEPLOYMENT=text-embedding-3-large`).

---

## 3. Confirm you have data-plane access to OpenAI

On the OpenAI resource → **Access Control (IAM)** → **Role assignments** tab.
You need **Cognitive Services OpenAI User** on yourself (or a managed identity
you run under). If it's missing and you can't assign it, ask someone with User
Access Administrator on the resource to add it for you. Without it, the ingest
and chat scripts return 403.

---

## 4. Local setup

```bash
git clone <this-repo> azure_rag_simple   # or copy the folder
cd azure_rag_simple
python -m venv .venv
source .venv/bin/activate
pip install -e .

az login
az account set --subscription "<your-subscription-id>"
```

`az login` is what `DefaultAzureCredential` uses to get a token for Azure OpenAI.

---

## 5. Fill in `.env`

```bash
cp .env.example .env
```

| `.env` variable | Where to find it in the portal |
|---|---|
| `OPENAI_ENDPOINT` | OpenAI resource → Overview → Endpoint (copy full `https://...` value) |
| `CHAT_DEPLOYMENT` | `gpt-4o` (must match your deployment name) |
| `EMBEDDING_DEPLOYMENT` | `text-embedding-3-large` (must match your deployment name) |
| `EMBEDDING_DIM` | `3072` |
| `INDEX_DIR` | `data/index` (default; where the FAISS files will be written) |

---

## 6. Prepare documents

1. Create `data/document_list.json`. Each entry has `doc_id`, `doc_type`,
   `title`, `date`, and either `file` (local filename under
   `data/documents/`) or `url` (remote download). See
   `data/document_list.example.json` for the shape, or rename
   `data/document_list.faa_sample.json` to use the 31 public FAA documents.
2. Drop any local-file PDFs into `data/documents/`. URL-only entries will be
   downloaded on first ingest.

---

## 7. Ingest

```bash
python scripts/ingest.py
```

Downloads any missing PDFs, extracts text + tables with pdfplumber (falling
back to pypdf), chunks to ~800 tokens, embeds with
`text-embedding-3-large`, and writes the FAISS index + metadata to
`data/index/`.

Re-runs are incremental per `doc_id`: old chunks for a re-ingested doc are
replaced with the new ones, new docs append.

---

## 8. Chat

```bash
python scripts/chat.py
```

Example questions:
- "What is our parental leave policy?" → should call `semantic_search`
- "List every contract mentioning Net 30." → should call `exhaustive_find`
- "Show me all policies published since 2024." → should call `filter_by_metadata`

Each response prints the answer, the tools the agent chose, and the cited
`doc_id`s.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `DefaultAzureCredential failed` | Run `az login` and `az account set --subscription <id>` |
| `403 Forbidden` from Azure OpenAI | You don't have **Cognitive Services OpenAI User** on the OpenAI resource; ask an admin to assign it |
| `ResourceNotFound` when embedding | Your deployment name in `.env` doesn't match the one in Azure OpenAI / Foundry |
| Ingest produces empty pages and warnings | PDF is a scanned image — run OCR (e.g. `ocrmypdf input.pdf output.pdf`) before ingesting |
| `FAISS index at ... is empty` at chat time | Run `python scripts/ingest.py` before `chat.py` |
| `FAISS index has N vectors but M metadata rows` | Delete `data/index/` and re-run ingest; the files got out of sync |

---

## Tear-down

If you created an Azure OpenAI resource just for this:

Portal → your resource group → **Delete resource group**. Standing cost drops
to $0.
