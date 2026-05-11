# Running the demo from Azure Machine Learning Studio

Step-by-step for when you can't install anything on your laptop (no Azure CLI,
no Python). You'll create an Azure ML workspace, spin up a compute instance
inside it, and run ingest + chat from the browser.

All authentication happens inside Azure; your machine is only a browser.

> Before you start: you need access to an Azure OpenAI resource with `gpt-4o`
> and `text-embedding-3-large` deployed, and the **Cognitive Services OpenAI
> User** role on it. If that's not set up, see `MANUAL_SETUP.md` sections 2–3.

---

## 1. Create an Azure Machine Learning workspace

1. Portal → search **Azure Machine Learning** → **+ Create** → **New workspace**.
2. **Basics** tab:
   - Subscription + resource group: your choice.
   - Workspace name: e.g. `mlw-ragsimple`.
   - Region: same region as your Azure OpenAI resource (e.g. `East US`).
   - Storage account / Key Vault / Application Insights / Container Registry:
     leave on **(new)** — Azure will create them automatically.
3. **Networking / Encryption / Identity / Tags**: defaults.
4. **Review + create** → **Create**.
5. When it finishes, open the workspace → **Launch studio** (or go to
   https://ml.azure.com).

---

## 2. Create a compute instance

1. ML Studio → left sidebar → **Compute** → **Compute instances** tab →
   **+ New**.
2. **Required settings**:
   - Compute name: e.g. `ci-ragsimple`.
   - VM type: **CPU**.
   - VM size: **Standard_DS3_v2** (4 cores, 14 GB). Smaller is fine for text-only
     ingest (`Standard_DS2_v2`).
3. **Review + Create**:
   - Scheduling: set an **auto-shutdown** after 60 min idle.
   - SSH: off.
   - Applications: defaults (JupyterLab + Terminal).
4. **Create**. Wait ~5 minutes until status is **Running**.

---

## 3. Open Terminal and JupyterLab

On the compute instance row, click **Terminal** (browser bash) and/or
**JupyterLab** (browser IDE). All commands below run in the browser terminal,
not on your laptop.

---

## 4. Get the project onto the compute instance

### Option A — upload a zip via JupyterLab

1. Zip the `azure_rag_simple` folder locally.
2. In JupyterLab, navigate to your user folder under `~/cloudfiles/code/Users/<you>`.
3. Drag the zip in, then in the terminal:
   ```bash
   cd ~/cloudfiles/code/Users/<you>
   unzip azure_rag_simple.zip
   cd azure_rag_simple
   ```

### Option B — git clone

```bash
cd ~/cloudfiles/code/Users/<you>
git clone <your-repo-url> azure_rag_simple
cd azure_rag_simple
```

> Keep the project under `~/cloudfiles/` so it survives compute instance
> stop/start. Anything outside is wiped on restart.

---

## 5. Create a Python 3.11 env and install

```bash
conda create -y -n ragsimple python=3.11
conda activate ragsimple
pip install -e .
```

Reactivate the env in any new terminal with `conda activate ragsimple`.

---

## 6. Authenticate to Azure

```bash
az login --use-device-code
```

Follow the printed instructions: open the URL, enter the code, sign in. Pick
your subscription:

```bash
az account set --subscription "<your-subscription-id>"
```

`DefaultAzureCredential` in the Python code will use this token to call Azure
OpenAI, the same identity that has the **Cognitive Services OpenAI User**
role.

---

## 7. Create `.env`

```bash
cp .env.example .env
```

Edit it in JupyterLab (right-click → Open With → Editor) or `nano .env`. Fill
in the five values (see `MANUAL_SETUP.md` step 5 for the table).

---

## 8. Prepare `document_list.json`

Either:
- Drop your own PDFs into `data/documents/` and write the matching
  `data/document_list.json` (see `data/document_list.example.json`).
- Or use the FAA sample — `cp data/document_list.faa_sample.json data/document_list.json`
  — which downloads 31 public PDFs on first ingest.

---

## 9. Ingest

```bash
python scripts/ingest.py
```

Expect ~2–3 minutes for the 31-PDF FAA sample over the Azure backbone. You'll
see one line per document as it downloads, extracts, chunks, embeds, and is
written to FAISS. On completion, `data/index/vectors.faiss` and
`data/index/metadata.jsonl` are persisted under `~/cloudfiles/`.

---

## 10. Chat

From the terminal:

```bash
python scripts/chat.py
```

Or from a notebook so Markdown renders:

1. In JupyterLab → **File** → **New** → **Notebook** → select the
   `ragsimple` kernel. (If the kernel isn't listed, run
   `python -m ipykernel install --user --name ragsimple --display-name "ragsimple"`
   in the terminal and refresh the browser.)
2. First cell:
   ```python
   import sys
   from pathlib import Path
   from dotenv import find_dotenv, load_dotenv

   env_path = find_dotenv(usecwd=True)
   if not env_path:
       raise FileNotFoundError("could not find .env — put it in the project root")
   load_dotenv(env_path, override=True)

   ROOT = Path(env_path).parent
   sys.path.insert(0, str(ROOT / "src"))

   from agent.agent import SimpleAgent
   from config import get_config

   cfg = get_config()
   index_dir = cfg.index_dir if cfg.index_dir.is_absolute() else ROOT / cfg.index_dir
   agent = SimpleAgent(
       openai_endpoint=cfg.openai_endpoint,
       index_dir=index_dir,
       embedding_dim=cfg.embedding_dim,
       chat_deployment=cfg.chat_deployment,
       embedding_deployment=cfg.embedding_deployment,
   )
   ```
3. Second cell:
   ```python
   from IPython.display import Markdown
   resp = agent.ask("What is our parental leave policy?")
   print("tools:", [t["name"] for t in resp.tool_calls])
   print("cited:", resp.cited_doc_ids)
   Markdown(resp.answer)
   ```

---

## 11. Stop the compute instance when done

Compute instances bill per minute of uptime. Stop from **Compute** → the
instance → **Stop**. The auto-shutdown also handles this. Restart later —
everything under `~/cloudfiles/` persists.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `az login` gives a device-code error | Open the printed URL manually, paste the code |
| `DefaultAzureCredential failed` | Re-run `az login --use-device-code`; check `az account show` |
| `403 Forbidden` from Azure OpenAI | Your user doesn't have **Cognitive Services OpenAI User** on the OpenAI resource |
| `ResourceNotFound` at embedding time | Deployment name in `.env` doesn't match the one in Foundry |
| `conda: command not found` | `source /anaconda/etc/profile.d/conda.sh` then `conda activate ragsimple` |
| Kernel missing in JupyterLab | `python -m ipykernel install --user --name ragsimple --display-name "ragsimple"`, refresh the browser |
| `FAISS index at ... is empty` | Run `python scripts/ingest.py` before `chat.py` |
| Ingest fails halfway | Re-run — `remove_doc` + `add` makes it idempotent per doc_id |
