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

The wheel installs source search, document ingestion, and online connections. Optional local ML runtimes and the Tesseract OCR executable depend on your system. For local model or semantic retrieval setup, install the wheel into your own Python 3.12 virtual environment and add the appropriate runtimes there. The wheel starts with an empty legal library. Ingest documents you have permission to use with `lawyer-ai ingest --legal-corpus path/to/corpus.json`.

To replace a tool installation with a newer local wheel, run `uv tool install --force --python 3.12 ./path-to-new.whl`, then check `lawyer-ai --version`. The user workspace lives separately from the tool environment. The source archive supports rebuilding with `uv build`.

PDF extraction and rendering use pypdfium2, available under Apache-2.0 or BSD-3-Clause. Its upstream wheels include PDFium and its third-party license notices. Preserve those notices if you bundle the dependency into an installer. [pypdfium2 licensing](https://github.com/pypdfium2-team/pypdfium2#licensing)

## Run from a checkout

Use Python 3.12 in a `uv` virtual environment. Run these commands from the project directory on Linux, WSL, macOS, or Windows PowerShell.

```text
uv venv --python 3.12 .venv
uv pip install -r requirements-local.txt
uv run --no-project python serve.py
```

Open <http://127.0.0.1:7860>. Use `serve.py --port 7861` if port 7860 is occupied. Press Ctrl+C in the server terminal to stop the app. If the environment is already activated, run `python serve.py` directly.

The workspace opens in source search mode. Use **Answer settings** to choose the retrieval method and source scope, and select a result's source button to inspect the indexed passage. With the `legacy` extra installed, `lawyer-ai serve --legacy` opens the original Gradio interface.

The lightweight install runs without a GPU, PyTorch, or model downloads. Use `requirements.txt` instead if you want the full development dependencies, including hardware-dependent ML packages. Scanned PDFs and images need the [Tesseract executable](https://tesseract-ocr.github.io/tessdoc/Installation.html) on your PATH. Run `tesseract --version` to check it.

## Load sources

You can upload a document and search it immediately. Try a question such as “What is the termination notice period in my document?” Browser uploads and conversation context belong to the current session. Refreshing the page starts a fresh session.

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
python ingest.py --replace --legal-corpus data/legal/local/official_corpus.json
```

The [extraction report](data/legal/normalization_report.json) lists provision counts and any withheld spans. The index covers numbered sections, constitutional articles, and the Preamble. Consult the PDFs for schedules, state variations, and publisher notes. **Legal editions** in Advanced settings lets you filter the current and historical collections. The default uses a named historical Act when the question explicitly mentions it. This selection does not determine which law applies to a particular event.

The raw PDFs, normalized text, and index stay local. The inventory and acquisition manifests record the reuse questions that remain before distributing the source files or a populated index to customers.

### Training data review

The [T01 audit](data/training/T01.audit.json) covers the pinned MIKE dataset. Reproduce it with `python -m training.audit data/training/local/T01.jsonl`. Its publisher declares CC BY 4.0. The audit found limited source links and repetitive responses in the linked subset. The Training screen reports the hold on factual fine-tuning and the approved row count.

## Configure model inference

The **Models** page detects system RAM, available disk space, and NVIDIA VRAM when visible to the host. It offers a searchable catalog of pinned open-weight checkpoints, including small language models. The catalog shows the license, checkpoint size, and estimated fit. Use **Download** to cache a checkpoint, then **Use model** to select it for chat. Fit estimates use the current memory reported to the server and can change if other applications or models are running.

To use your own checkpoint, place a Transformers safetensors model folder or a GGUF file in the model directory shown in **Models** and refresh the catalog. Install the runtime appropriate to the checkpoint. Catalog downloads use Hugging Face. Previously installed models run from local files.

Save a YAML file such as `local.yaml` in the project directory. Pass `--config local.yaml` to `serve.py`, `ingest.py`, and `evaluate.py` as applicable, or set `AI_LAWYER_CONFIG` for all three. Explicit local file paths are relative to the configuration file unless absolute. The [default config](configs/default.yaml) lists the retrieval and server settings.

### PyTorch on CPU, NVIDIA CUDA, or Apple Silicon

Install the [PyTorch build for your system](https://pytorch.org/get-started/locally/) in the same virtual environment, then install the model runtime.

```text
uv pip install transformers accelerate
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

### GGUF on CPU

Install [llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/#installation) using the instructions for your platform. Point the config to a compatible local instruct GGUF file.

```yaml
answer_mode: model
model:
  gguf_path: ./models_store/model.gguf
  max_new_tokens: 256
```

### Optional semantic retrieval

Install `sentence-transformers` in the environment with your selected PyTorch build. Add the following settings to your configuration and rebuild your legal index with `--replace`.

```yaml
retrieval:
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
  reranker_model: cross-encoder/ms-marco-MiniLM-L6-v2
```

Choose **Semantic search** or **Hybrid search** in Answer settings, and enable the optional cross-encoder in Advanced settings. The workspace builds a dense index on its first semantic query if the existing index uses keyword search. Rebuilding with `ingest.py --replace` lets you persist those embeddings for future launches. Use local model directories for an offline setup. After priming a Hugging Face cache, set `HF_HUB_OFFLINE=1` to force offline operation.

With `answer_mode: model` configured, select **Local model** to generate a draft. Choose **Off** under retrieval to generate without indexed sources. Temperature and output token limits apply to generation. Changes to document chunk size apply to subsequent uploads.

### Online providers

Choose **Online model** and select OpenAI, Anthropic, or Gemini. Enter a provider API key and use **Test & list models**, or enter a model ID directly if your key has restricted model-list permissions. The provider bills usage to that key's account. OpenAI generation uses provider-managed sampling.

The app keeps the key in the active tab and sends it with each authenticated request to the selected provider. It sends the question, applicable recent conversation, and any selected retrieval passages. Uploaded excerpts require a separate opt-in and are excluded from later online requests when sharing is off. **Clear key** clears the provider fields in the tab. The source-search and local-model modes do not send question or file content to a provider.

## Local data and verification

The server binds to loopback. The workspace stores the upload index and recent conversation in memory for the current browser session. File extraction uses temporary files, which the workspace removes once extraction completes. The legacy Gradio interface has its own temporary file cache.

Run the tests and the sample retrieval benchmark with these commands.

```text
uv pip install pytest
uv run --no-project python -m pytest -q
uv run --no-project python evaluate.py
```

The project ships no trained legal adapter or verified production corpus. The sample evaluation checks retrieval wiring on placeholder data. Evaluate any deployed corpus and model on representative labeled queries before relying on them for legal research.
