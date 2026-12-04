# Lawyer AI

Lawyer AI is a single-user local application for searching Indian legal sources and asking questions about documents. It supports PDF, DOCX, TXT, JPEG, and PNG. Source search shows matching passages and where they came from. Optional model mode drafts an answer from those passages.

## Install the release

Download the wheel and its `SHA256SUMS` from the release folder. With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run these commands from the directory containing the wheel:

```text
uv tool install --python 3.12 ./lawyer_ai-0.1.0rc3-py3-none-any.whl
lawyer-ai doctor
lawyer-ai serve
```

Open <http://127.0.0.1:7860>. Use `lawyer-ai serve --port 7861` if the port is occupied. The packaged app stores data in your platform's per-user application data directory. `lawyer-ai doctor` shows the actual paths. Set `AI_LAWYER_HOME` to choose another writable workspace, and put optional runtime settings in `config.yaml` there or pass `--config`.

The wheel installs keyword and semantic search, document ingestion, and online connections. For local answer generation or a custom embedding model, install the wheel into your own Python 3.12 virtual environment and add the appropriate runtimes there. Scanned files also require the Tesseract executable. The wheel starts with an empty legal library. Ingest documents you have permission to use with `lawyer-ai ingest --legal-corpus path/to/corpus.json`.

To replace a tool installation with a newer local wheel, run `uv tool install --force --python 3.12 ./path-to-new.whl`, then check `lawyer-ai --version`. The user workspace lives separately from the tool environment. The source archive supports rebuilding with `uv build`.

PDF extraction and rendering use pypdfium2, available under Apache-2.0 or BSD-3-Clause. Its upstream wheels include PDFium and its third-party license notices. Preserve those notices if you bundle the dependency into an installer. [pypdfium2 licensing](https://github.com/pypdfium2-team/pypdfium2#licensing)

## Run from a checkout

Use Python 3.12 in a `uv` virtual environment. Run these commands from the project directory on Linux, WSL, macOS, or Windows PowerShell.

```text
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
uv run --no-project python serve.py
```

Open <http://127.0.0.1:7860>. Use `serve.py --port 7861` if port 7860 is occupied. Press Ctrl+C in the server terminal to stop the app. If the environment is already activated, run `python serve.py` directly.

Use **Answer settings** to choose the answer mode, retrieval method, and source scope for your next question. On desktop, the panel stays below the header and scrolls independently of the conversation. On smaller screens, use the **Settings** button in the header to open the scrollable drawer. Select a result's source button to inspect the indexed passage.

Source Search gives a short reviewed summary for selected statutory questions and focused excerpts for other matches. Model modes can draft an answer from retrieved material. A draft with an unmatched legal citation or a time limit absent from the sources gives way to the indexed excerpts. Web results appear separately. With retrieval off, model output has no indexed source check.

The base install supports keyword search without a GPU, PyTorch, or model downloads. `requirements.txt` installs the project from the checkout using the dependencies in `pyproject.toml`. Install optional features as needed.

| Feature | Install from the project directory |
| --- | --- |
| Local Transformers inference | `uv pip install ".[models]"` |
| Custom embeddings and reranking | `uv pip install ".[retrieval]"` |
| LoRA fine-tuning | `uv pip install ".[training]"` |
| GGUF inference with the default CPU build | `uv pip install ".[gguf]"` |
| Tests | `uv pip install ".[test]"` |

Scanned PDFs and images need the Tesseract executable on your PATH. Run `tesseract --version` to check it. [Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html)

## Load sources

You can upload a document and search it in the same session. Retrieval starts **Off**. Select **Keyword search** under **Retrieval (RAG)**, then try “What is the termination notice period in my document?” Browser uploads and conversation context belong to the current session. Refreshing the page starts a fresh session.

To enable legal search, ingest one or more UTF-8 JSON files containing legal records, then start or restart the server. Each record needs a stable `document_id` and `text`. Include `title`, `section`, `subsection`, `clause`, jurisdiction, effective dates, status, and the official `source_url` as applicable. See the [sample format](data/legal/sample_corpus.json).

```text
uv run --no-project python ingest.py --legal-corpus path/to/verified-corpus.json
uv run --no-project python serve.py
```

The repository ships placeholder records for testing. For a demo, use `data/legal/sample_corpus.json` in the ingestion command and search for “Section 318 BNS”. The UI labels the demo corpus. Before using the app for actual legal research, replace the demo index with a verified corpus from official sources.

```text
uv run --no-project python ingest.py --replace --legal-corpus path/to/verified-corpus.json
```

Ingestion updates legal records that share a chunk identifier. Use `--replace` to remove records no longer in the input or rebuild after changing embedding models. The resulting index is stored locally under `indexes/legal/`. Only use index files you generated and control. The on-disk index uses Python pickle.

### Local official corpus

The [acquisition manifest](data/acquired_sources.json) records the editions, origins and checksums of the nine local PDFs. With those files in `data/legal/local/`, rebuild the provision index with:

```text
python -m legal.normalize_official
python ingest.py --replace --legal-corpus data/legal/local/official_corpus.json data/legal/reviewed_provisions.json
```

The [reviewed provisions](data/legal/reviewed_provisions.json) add selected sources on motor vehicles, education, income tax, labour, disability employment protections, waste and air pollution, and prenatal diagnostic testing. Each entry links to an official source. The workspace displays these entries as summaries.

The [extraction report](data/legal/normalization_report.json) lists provision counts and any withheld spans. The index covers numbered sections, constitutional articles, and the Preamble. Consult the PDFs for schedules, state variations, and publisher notes. **Legal editions** in Advanced settings lets you filter the current and historical collections. The default uses a named historical Act when the question explicitly mentions it. This selection does not determine which law applies to a particular event.

Git records the acquired PDFs, normalized corpus, audited training dataset, legal index, and checkpoint snapshots. The PDFs, index and model weights use Git LFS. Use `git lfs pull` after fetching a revision from a remote that contains these objects. Release archives exclude these assets. The inventory and acquisition manifests record the reuse questions that remain before distributing the source files or a populated index to customers.

### Training data review

The [T01 audit](data/training/T01.audit.json) covers the pinned MIKE dataset. Reproduce it with `python -m training.audit data/training/local/T01.jsonl`. Its publisher declares CC BY 4.0. The audit found limited source links and repetitive responses in the linked subset. The Training screen reports the hold on factual fine-tuning and the approved row count.

### Fine-tune a local model

Install the training extra in the app environment with `uv pip install ".[training]"`. If using NVIDIA acceleration, install a CUDA-enabled PyTorch build appropriate for your system. Sign in to a local profile, open **Training**, and choose a dataset. You can try the synthetic contract-clause exercise, import your own JSONL file, or search public Hugging Face datasets and import a compatible file.

Use **Models** to download a supported small base model if needed. Select the dataset, model, and training settings, then click **Start fine-tuning**. The app groups related examples into the same split, trains LoRA weights on the answer tokens, and reports held-out loss before and after training. This measures fit to that dataset. The synthetic exercise verifies the workflow on fictional clauses.

Use **Use in Chat** to load a completed adapter with its base model. Imported datasets live under `data/training/profiles/` and adapters and job reports under `models_store/training/` within the configured workspace. Jobs can be cancelled, and a restart preserves completed adapters and marks unfinished runs interrupted. Remote search and import contact Hugging Face. Fine-tuning runs locally.

## Configure model inference

The [checkpoint manifest](data/model_snapshots.json) records the versions stored in `models_store/checkpoints/`, including upstream revisions, licenses, and SHA-256 checksums. To load a stored generation checkpoint directly, set `model.base_model` to its snapshot folder in your configuration.

The **Models** page detects system RAM, available disk space, and NVIDIA VRAM when visible to the host. It offers a searchable catalog of pinned open-weight checkpoints, including small language models. The catalog shows the license, checkpoint size, and estimated fit. Use **Download** to cache a checkpoint, then **Use model** to select it for chat. Fit estimates use the current memory reported to the server and can change if other applications or models are running.

To use your own checkpoint, place a Transformers safetensors model folder or a GGUF file in the model directory shown in **Models** and refresh the catalog. Install the runtime appropriate to the checkpoint. Catalog downloads use Hugging Face. Previously installed models run from local files.

Save a YAML file such as `local.yaml` in the project directory. Pass `--config local.yaml` to `serve.py`, `ingest.py`, and `evaluate.py` as applicable, or set `AI_LAWYER_CONFIG` for all three. Explicit local file paths are relative to the configuration file unless absolute. The [default config](configs/default.yaml) lists the retrieval and server settings.

### PyTorch on CPU, NVIDIA CUDA, or Apple Silicon

Install the [PyTorch build for your system](https://pytorch.org/get-started/locally/) in the same virtual environment, then install the model runtime.

```text
uv pip install ".[models]"
```

```yaml
answer_mode: model
model:
  base_model: HuggingFaceTB/SmolLM2-360M-Instruct
  device: auto
  quantization: none
  max_new_tokens: 256
```

`auto` selects CUDA, Apple MPS, or CPU based on PyTorch availability. You can set the device directly. The example uses a [small general-purpose model](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) for testing the setup. Choose a checkpoint that fits your available RAM or VRAM. A Hugging Face model ID may trigger a first-use download. For an offline setup, download the model in advance and set `base_model` to its local folder. For CUDA 4-bit or 8-bit inference, install `bitsandbytes` and set `quantization` to `4bit` or `8bit`. To use an existing LoRA adapter, install `peft` and set `adapter_dir` to the local adapter directory.

### GGUF on CPU or NVIDIA GPU

When the imported `Qwen3-4B-Q4_K_M.gguf` checkpoint is available and fits the hardware, a new workspace starts in **Local model** mode with Qwen3 selected. You can switch models or modes in Answer settings.

Install [llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/#installation) for your platform. Use a CUDA-enabled build for NVIDIA offload. Put a local instruct GGUF file directly in the model directory to select it in **Models**, or set its path in the server configuration. Use `device: cpu` to force CPU inference.

```yaml
answer_mode: model
model:
  gguf_path: ./models_store/model.gguf
  max_new_tokens: 256
```

### Semantic and hybrid retrieval

In **Answer settings**, click **Enable semantic search**. The app uses the pinned [English MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) on NVIDIA CUDA when CUDA-enabled PyTorch and Transformers are installed. Otherwise it uses the [CPU ONNX model](https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx/tree/d13954661f83248295ba75c1ed411eef3b7b936e). The first setup may download about 90 MB. Later setups reuse the saved legal embeddings when the source text and model revision match. Keyword search remains available during setup. Choose **Semantic search** to search by meaning or **Hybrid search** to combine keyword and semantic rankings. The app embeds uploads locally when you search them.

To use a custom embedding model or reranker, install `sentence-transformers` with your selected PyTorch build and configure them in YAML.

```yaml
retrieval:
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
  reranker_model: cross-encoder/ms-marco-MiniLM-L6-v2
```

With the retrieval extra installed, the checkout detects the bundled MiniLM cross-encoder. Enable it under **Advanced settings → Reranker**. **Hybrid search** combines keyword and semantic rankings with reciprocal rank fusion before the cross-encoder reranks the candidates. Direct provision lookups and reviewed answers have their own lookup paths. Use `ingest.py --replace` with a custom embedding model to persist its legal embeddings. After caching model files, set `HF_HUB_OFFLINE=1` to force offline operation.

With `answer_mode: model` configured, select **Local model** to generate a draft for broader questions. Reviewed questions can return a curated summary. Other grounded model requests ask the model to explain the retrieved passages, including direct provision and document questions. The local model selector shows when the selected model is loading or ready. Drafts with unsupported citations, time periods, or monetary amounts fall back to indexed wording. Choose **Off** under retrieval to generate without indexed sources. Temperature and output token limits apply to generation. In **Advanced settings**, set how many candidates each enabled retrieval method scores, how many passages can be returned, and the minimum score required to return matches. Set document chunk size and overlap in words before uploading. Upload the same file again to rebuild its chunks with the new settings.

### Online providers

Choose **Online model** and select OpenAI, Anthropic, or Gemini. Enter a provider API key and use **Test & list models**, or enter a model ID directly if your key has restricted model-list permissions. The provider bills usage to that key's account. OpenAI generation uses provider-managed sampling.

The app keeps the key in the active tab and sends it with each authenticated request to the selected provider. It sends the question, applicable recent conversation, and any selected retrieval passages. Uploaded excerpts require a separate opt-in and are excluded from later online requests when sharing is off. **Clear key** clears the provider fields in the tab.

### Web search

Turn on **Search the web** in **Answer settings** and enter a LangSearch API key, or set `LANGSEARCH_API_KEY` in the server environment before starting the app. Use **Web search terms** to send a narrower query. When the field is blank, LangSearch receives your current question. Web results appear separately from indexed legal citations and model answers. To see web results alone, select **Source search** and set **Retrieval (RAG)** to **Off**. [LangSearch API](https://docs.langsearch.com/reference/search-api-guide)

## Local data and verification

The server binds to loopback. Open **History** to create a local profile or sign in. Signed-in chats are saved to SQLite under the configured `conversations_dir` and remain available after a server restart. **New research** starts a fresh chat and keeps earlier chats in History. A guest chat lasts for the current browser session.

Saved chats include the questions, answers, and cited excerpts. API keys stay out of history. The database uses local filesystem permissions. Attachments themselves are extracted in temporary storage and searchable only in the current workspace; signed-in users need to reattach files after switching chats or reloading.

Run the tests and the sample retrieval benchmark with these commands.

```text
uv pip install ".[test]"
uv run --no-project python -m pytest -q
uv run --no-project python evaluate.py
```

Use `python -m evaluation.answer_quality --output answer-evaluation.json` from a checkout with the official library indexed and the preview running on port 7869. It tests keyword, semantic, hybrid, and retrieval-off configurations against labeled questions and records the actual responses. Use `--cases evaluation/indian_law_holdout.json` for the separate challenge set. The factual score checks required phrases and should be paired with reading the answers for accuracy and tone.

The project ships no trained legal adapter or verified production corpus. The sample evaluation checks retrieval wiring on placeholder data. Evaluate any deployed corpus and model on representative labeled queries before relying on them for legal research.
