# Lawyer AI

A local web application for researching Indian legal materials and searching uploaded documents.

## Project status

Active development. Package version `0.1.0rc3`. Last updated 10 December 2026. The application baseline for this documentation is commit `ed07a24` from 4 December 2026.

| Feature | Status | Notes |
| --- | --- | --- |
| Local workspace and legal source search | Completed | Started the server, ingested the demo corpus, and retrieved an indexed provision. Tests cover reviewed summaries, edition selection, and citation checks. |
| Uploads and document search | Completed | Verified TXT upload and retrieval with a synthetic lease. PDF, DOCX, JPEG, and PNG are implemented. The installed smoke script includes PDF, DOCX, and OCR checks. |
| Semantic and hybrid retrieval | Completed | Verified semantic setup from existing weights and hybrid retrieval of a synthetic upload. |
| Cross-encoder reranking | Completed | A live hybrid search with the bundled reranker ranked the relevant synthetic lease first. |
| Local Transformers generation and model catalog | Completed | Opened the catalog and generated text with a local SmolLM2-135M checkpoint. Live catalog downloads are To be confirmed. |
| GGUF generation | In Progress | Implemented with backend tests using test doubles. Live platform and offload verification is To be confirmed. |
| Local profiles and chat history | Completed | Verified profile sign-in and a saved conversation. Automated tests cover persistence and isolation. |
| Online models and web search | In Progress | Implemented with mocked provider tests. Live credentialed checks are To be confirmed. |
| Dataset management and LoRA training | In Progress | Verified the signed-in dataset workspace. Full training and adapter reuse are To be confirmed. |
| Production corpus | Planned | The checkout contains acquired and normalized material. Production coverage, maintenance, and redistribution permissions are To be confirmed. |

## Table of contents

- [Project status](#project-status)
- [Overview](#overview)
- [Key features](#key-features)
- [Screenshots](#screenshots)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation and setup](#installation-and-setup)
- [Configuration](#configuration)
- [Running the application](#running-the-application)
- [User guide](#user-guide)
- [API reference](#api-reference)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing, licence, and acknowledgements](#contributing-licence-and-acknowledgements)

## Overview

Lawyer AI helps a person working with Indian legal materials locate an indexed provision, read the supporting text, or find language in their own documents. It supports individual research from a browser connected to a loopback server. Source search returns indexed wording or a reviewed summary where available. Local and online models can draft an explanation using retrieved material.

Coverage depends on the indexed corpus, its editions, and any uploaded text. Demo records are placeholders. The acquired corpus is a separate collection with documented source and reuse questions. Generated explanations can contain unsupported claims, and automated citation, amount, and duration checks cover only specific failure modes. Treat results as research material and check the original source before relying on an answer.

## Key features

- Search indexed legal materials by keyword, semantic similarity, or a hybrid of both. Filter the legal library by edition and inspect supporting passages.
- Extract text from PDF, DOCX, TXT, JPEG, and PNG. Tesseract supplies OCR for scanned material. Upload retrieval is scoped to the current workspace.
- Generate with local Transformers or GGUF models, or connect to OpenAI, Anthropic, or Gemini. LangSearch can return web results separately.
- Save conversations in a local profile. Browse available models and, with the training runtime installed, manage datasets and train local LoRA adapters.

## Screenshots

![Chat workspace with a question composer and answer settings](docs/images/01-chat-workspace.png)

Chat with the answer settings panel on the right. All screenshots use demo data at 1440 × 900. Workflow screenshots appear in the [user guide](#user-guide).

## Tech stack

Version ranges below are declared in [pyproject.toml](pyproject.toml). The final column describes technical benefits.

### Interface and service

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| Python | 3.12 or later | Runtime and CLI | Provides a common runtime for the web service, ingestion, and ML libraries. |
| HTML, CSS, JavaScript | Browser-provided | Web interface | Serves the interface without a frontend build step. |
| FastAPI | 0.128 to below 1 | HTTP API | Supports typed request validation. |
| Uvicorn | 0.40 to below 1 | ASGI server | Runs the local FastAPI application. |
| Pydantic | 2.5 to below 3 | Request and data models | Validates typed boundaries. |
| SQLite | Python runtime-provided | Local profiles and history | Stores relational data in a local file. |

### Retrieval, documents, and models

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| rank-bm25 | 0.2.2 | Keyword ranking | Scores lexical matches without a model runtime. |
| NumPy, ONNX Runtime, Tokenizers | 1.26 to below 3, 1.23.2 to below 2, 0.22 to below 1 | Dense retrieval and CPU embedding | Support vector operations and local CPU inference. |
| Sentence Transformers | 3 to below 7 | Custom embeddings and reranking | Supports embedding and cross-encoder models. |
| pypdfium2, python-docx, Pillow | 5.15.2 to below 6, 1.1 to below 2, 10 to below 14 | PDF, DOCX, and image processing | Provide document extraction and rendering primitives. |
| pytesseract, Tesseract | 0.3.10 to below 0.4, system executable | OCR | Connects image processing to a local OCR engine. |
| PyTorch, Transformers, Accelerate | 2.5 or later, 4.40 to below 6 for inference, 1 to below 2 | Local model inference | Support model loading and hardware-specific execution. |
| llama-cpp-python | 0.3 to below 1 | GGUF inference | Supports local quantized model files. |
| PEFT | 0.17 to below 1 | LoRA training | Supports training and loading adapters. |
| Hugging Face Hub | 0.34 to below 3 | Checkpoint and dataset access | Supports pinned revisions and local caching. |

## Architecture

### System components

```mermaid
flowchart LR
    Browser[Browser] --> API[FastAPI]
    API --> Pipeline[Research pipeline]
    Pipeline --> Library[Legal index]
    Pipeline --> Uploads[Workspace upload index]
    Pipeline --> Models[Local or online model]
    API --> History[(SQLite history)]
    API --> Web[Optional LangSearch]
```

FastAPI manages workspace state. The pipeline searches the configured source scope and selects a source-based result or model draft. Online models and web search use separate, opt-in request paths.

### Data flow

```mermaid
flowchart TD
    Corpus[Legal records] --> Ingest[Ingestion]
    Ingest --> Legal[Local legal index]
    File[Uploaded file] --> Extract[Text extraction and chunking]
    Extract --> Session[Session index]
    Legal --> Retrieve[Retrieval]
    Session --> Retrieve
    Retrieve --> Result[Reviewed summary, excerpt, draft, or abstention]
    Result --> Browser[Browser]
    Result --> History[(Signed-in history)]
```

The legal index persists on disk. Uploads are indexed for the session. Signed-in history retains displayed answers and cited excerpts.

### Main request sequence

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI
    participant P as Research pipeline
    participant M as Model
    B->>A: Send question and answer settings
    A->>P: Pass question and workspace context
    P->>P: Resolve sources and retrieval strategy
    opt Generation is needed
        P->>M: Generate from the selected context
        M-->>P: Return draft
        P->>P: Check draft against indexed evidence when enabled
    end
    P-->>A: Return answer and supporting sources
    A-->>B: Return result
```

The browser selects retrieval, source scope, and answer mode for each request. The backend can return a reviewed summary, source wording, a draft, or an abstention.

### Database

```mermaid
erDiagram
    PROFILES ||--o{ LOGINS : owns
    PROFILES ||--o{ CONVERSATIONS : owns
    CONVERSATIONS ||--o{ TURNS : contains
    SETTINGS {
        text name PK
        blob value
    }
```

Profiles own logins and conversations. Conversations contain turns. Application settings have a separate table. [Architecture guide](docs/ARCHITECTURE.md)

## Project structure

| Path | Purpose |
| --- | --- |
| [app/](app/) | Web service, CLI entry point, and static interface. |
| [core/](core/), [legal/](legal/), [safety/](safety/) | Configuration, research pipeline, legal lookup, and output checks. |
| [documents/](documents/), [rag/](rag/) | Extraction, chunking, indexing, retrieval, and reranking. |
| [memory/](memory/), [models/](models/), [training/](training/) | History, model runtimes, providers, and adapter jobs. |
| [configs/](configs/), [data/](data/) | Default configuration, demo data, and acquisition records. |
| [evaluation/](evaluation/), [tests/](tests/) | Benchmarks, test cases, and smoke checks. |

## Prerequisites

Install Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Use Git for checkout-based setup. Git LFS is needed to retrieve selected large tracked assets. OCR requires Tesseract on the system path. Base keyword search runs without GPU dependencies. Model, embedding, and training runtimes require additional packages and may require model downloads. Review checkpoint sizes before fetching large assets. [Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html)

## Installation and setup

1. Obtain the project checkout or a source archive, then open a terminal in its root directory. Release artifact availability is To be confirmed.
2. Follow the commands for your platform. Linux x86-64 was tested with an existing environment and demo workspace. I also installed the checkout in a fresh Linux virtual environment using cached packages. Fresh-machine setup and native Windows, WSL 2, and macOS are To be confirmed.
3. Add optional dependencies only for the workflow you intend to use.

### Linux, macOS, and WSL 2

On WSL 2, open a Linux shell inside the distribution. On Linux and macOS, use the local shell.

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
.venv/bin/python --version
```

### Native Windows

Run from PowerShell.

```powershell
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe --version
```

### Optional features and wheel installation

| Feature | Command from the checkout |
| --- | --- |
| Transformers inference | `uv pip install ".[models]"` |
| Custom embeddings and reranking | `uv pip install ".[retrieval]"` |
| LoRA training | `uv pip install ".[training]"` |
| GGUF inference | `uv pip install ".[gguf]"` |
| Test suite | `uv pip install ".[test]"` |

Use a [PyTorch build for your platform](https://pytorch.org/get-started/locally/) where specific acceleration is needed. CUDA quantization with Transformers requires bitsandbytes. For GGUF offload, consult the [llama-cpp-python installation guide](https://llama-cpp-python.readthedocs.io/en/latest/#installation).

If you already have the release wheel and its `SHA256SUMS`, verify the checksum before installing. Build locally with `uv build` if you have the source. A wheel installation starts with an empty legal library and stores data in the per-user application directory.

```bash
uv tool install --python 3.12 ./lawyer_ai-0.1.0rc3-py3-none-any.whl
lawyer-ai doctor
```

### Standalone downloads

Choose the matching x64 archive from GitHub Releases when a release is available. Extract the entire archive and keep the executable beside its bundled files. Python, Node, and the CUDA Toolkit are unnecessary at runtime.

| Asset suffix | Use |
| --- | --- |
| `windows-x64-cpu.zip` | Windows x64 with CPU inference. |
| `windows-x64-cuda.zip` | Windows x64 with a compatible NVIDIA driver. Can use CPU when CUDA is unavailable. |
| `linux-x64-cpu.tar.gz` | Linux x86-64 with CPU inference. |
| `linux-x64-cuda.tar.gz` | Linux x86-64 with a compatible NVIDIA driver. Can use CPU when CUDA is unavailable. |

Linux targets glibc 2.35 or later, using Ubuntu 22.04 as the build baseline. Windows targets 64-bit Windows 10 or 11. The base workspace uses less memory than local generation. Allow several gigabytes of free RAM and disk for small models, and check the model catalog's fit estimate before downloading a checkpoint. CUDA archives occupy multiple gigabytes and weights need separate storage. For CUDA, use a driver from branch **R595** or later that supports your GPU. NVIDIA lists **595.45.04** as the Linux driver for CUDA 13.2 GA and provides Windows R595 drivers such as **595.79**. The R580 branch offers limited CUDA 13.x minor-version compatibility. [NVIDIA CUDA driver table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-driver) · [Windows R595 driver](https://www.nvidia.com/download/driverResults.aspx/265442/en-us/1000/)

Before extracting, download `SHA256SUMS.txt` and verify the files for the selected platform and variant. Replace the example filename with the release asset name.

```bash
grep -F '  lawyer-ai-v1.0.0-linux-x64-cpu.tar.gz' SHA256SUMS.txt | sha256sum -c -
```

```powershell
$checks = Get-Content .\SHA256SUMS.txt | Where-Object { $_ -like '*  lawyer-ai-v1.0.0-windows-x64-cpu.zip*' }
if (!$checks) { throw 'No matching checksums' }
foreach ($line in $checks) {
    $expected, $name = $line -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $name).Hash -ine $expected) {
        throw "Checksum mismatch for $name"
    }
}
```

If an archive is split, download and verify every part. Concatenate them in numeric order. The release notes include the exact commands for each split asset.

```bash
cat lawyer-ai-v1.0.0-linux-x64-cuda.tar.gz.part[0-9][0-9][0-9] > lawyer-ai-v1.0.0-linux-x64-cuda.tar.gz
tar -xzf lawyer-ai-v1.0.0-linux-x64-cuda.tar.gz
./lawyer-ai/lawyer-ai
```

```powershell
$archive = 'lawyer-ai-v1.0.0-windows-x64-cuda.zip'
$out = [IO.File]::Create((Join-Path (Get-Location) $archive))
try {
    Get-ChildItem -File "$archive.part???" | Sort-Object Name | ForEach-Object {
        $part = $_.OpenRead()
        try { $part.CopyTo($out) } finally { $part.Dispose() }
    }
} finally { $out.Dispose() }
tar.exe -xf $archive
.\lawyer-ai\lawyer-ai.exe
```

For a single archive, extract it directly and run the same executable. Windows SmartScreen or antivirus may warn about unsigned executables. Verify the checksum and your trusted release source before opening one. Tesseract remains a system prerequisite for OCR. Standalone builds include the Torch runtime. GGUF requires the separate llama-cpp-python runtime available with the source installation. Build instructions and release checks are in [RELEASING.md](docs/RELEASING.md).

### Docker

The [Docker guide](docs/DOCKER.md) covers the CPU image, persistent workspace storage, and the optional GPU overlay.

## Configuration

| Name | Required | Default | Description |
| --- | --- | --- | --- |
| `AI_LAWYER_HOME` | No | Checkout root in source mode, platform user-data directory for an installed package | Overrides the workspace root. |
| `AI_LAWYER_CONFIG` | No | Workspace `config.yaml`, then checkout defaults when applicable | Selects a YAML file. An explicit `--config` takes precedence. |
| `LANGSEARCH_API_KEY` | Only for host-configured web search | Unset | Supplies a LangSearch key when a request does not provide one. |
| `HF_HUB_OFFLINE` | No | Unset | Set to `1` to use the Hugging Face Hub client's offline mode with available local files. |

See [default configuration](configs/default.yaml). Relative configured paths resolve from the YAML file. To force CPU for a configured local model, set `model.device: cpu`. Transformers supports `auto` selection from CUDA, Apple MPS, and CPU where available. GGUF uses its own runtime. For a local checkpoint, set `model.base_model` to its snapshot directory or `model.gguf_path` to the file. [Pinned checkpoints and their licences](data/model_snapshots.json)

## Running the application

1. From the checkout, run the app using the environment created during setup.

   ```bash
   uv run --no-project python serve.py
   ```

   For an installed wheel, run `lawyer-ai serve`. Both entry points accept `--config` and `--port`. The server defaults to loopback port 7860.
2. Open [the local workspace](http://127.0.0.1:7860/). Confirm the header shows **Local**.
3. Press Ctrl+C in the server terminal to stop it.

### Run an extracted standalone release

Run `lawyer-ai.exe` on Windows or `./lawyer-ai` from the extracted directory on Linux. The app starts on loopback and opens the default browser after the health check. The preferred port is 8000. If occupied, the app selects a free port and prints its URL. The checkout and installed Python CLI continue to use their documented launch commands.

| Flag | Purpose |
| --- | --- |
| `--port NUMBER` | Change the preferred port. The `LAWYER_PORT` environment variable provides the default override. Pass `0` to select a free port. |
| `--no-browser` | Start the server and print its URL. |
| `--device auto\|cpu\|cuda` | Choose the local device preference. Automatic selection uses CUDA if PyTorch can access it, with CPU fallback. |
| `--models-dir PATH` | Use a different directory for imported models. |
| `--config PATH` | Load a YAML configuration file. |
| `--version` | Print the standalone build version. |
| `--selftest` | Verify the server, frontend assets, and tiny offline CPU inference, then exit. |

The standalone app writes data, configuration, logs, and caches under `%LOCALAPPDATA%\LawyerAI` on Windows or `~/.local/share/LawyerAI` on Linux by default. `AI_LAWYER_HOME` selects another writable workspace. The app log is `lawyer-ai.log` in that workspace.

The bundles contain neither model weights nor the legal corpus. On the first online launch with default model settings, the standalone app queues the smallest catalog checkpoint, SmolLM2-135M, in the background. It downloads approximately 269 MB of weights, reports progress in **Models**, and checks the weight SHA-256. Set `HF_HUB_OFFLINE=1` before launching to skip this download and use compatible cached or imported weights. If the download fails, the workspace can still open and the **Models** page can retry it. Use the separate ingestion workflow to add legal material.

## User guide

### Search a legal provision

1. In an empty demo workspace, ingest the sample corpus before starting the server. Point `AI_LAWYER_HOME` at a new writable directory to keep demo data separate from your legal index.

   ```bash
   uv run --no-project python ingest.py --legal-corpus data/legal/sample_corpus.json
   ```

2. In Answer settings, choose **Source search**, **Keyword search**, and **Legal library only**. Retrieval defaults to **Off**. On a smaller screen, open Answer settings from the **Settings** button.
3. Ask “What does Section 318 of the BNS say?” Expect a demo-marked excerpt with a source button. Select that button to inspect the indexed wording.

![Statutory lookup with a demo-marked source excerpt](docs/images/02-legal-source-search.png)

![Opened source detail showing provenance and indexed wording](docs/images/03-source-passage.png)

### Search an uploaded document

1. Open **Documents** and select **Upload files**, or choose **Attach** in Chat. Use a TXT fixture containing “The tenancy agreement requires thirty calendar days of written termination notice.”
2. Confirm the file appears under uploads. In Chat, select **Source search**, **Keyword search**, and **My uploads only**.
3. Ask about the termination notice in the document. Expect the matching wording with a source button for the uploaded file.

![Documents screen with the indexed demo legal library](docs/images/04-documents-library.png)

![Uploads view listing the synthetic lease](docs/images/05-document-upload.png)

![Chat result quoting the synthetic lease notice clause](docs/images/06-document-answer.png)

### Save and reopen a conversation

1. Open **History**, then create or sign in to a local profile.
2. Ask a demo question in Chat. Return to **History** and select the saved conversation. Expect the displayed answer and previously cited excerpts to reopen.
3. Reattach files after switching conversations or reloading if you need to search them again.

![History screen with the local profile form and empty credential fields](docs/images/07-profile-sign-in.png)

![History view showing a saved synthetic conversation](docs/images/08-saved-history.png)

### Select and use a local model

1. Install the relevant runtime. Open **Models**, choose an installed compatible checkpoint, and select **Use model**. A download can be large. The model inventory reports size and estimated fit.
2. Ask a question that needs local generation. The local model selector reports loading and readiness. With retrieval enabled, a draft can fall back to indexed wording if the app cannot verify its claims with the available checks.
3. For a basic check, set retrieval to **Off**, select a local model, and ask for the capital of France. Expect a model draft without indexed sources.

![Model catalog with installed checkpoints and hardware estimates](docs/images/09-model-catalog.png)

The local model directory was hidden for this capture.

![Local answer settings showing that the selected model is ready](docs/images/10-local-model-ready.png)

![Local model answer to the demo question with retrieval off](docs/images/11-local-model-answer.png)

The [SmolLM2-360M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) describes the default Transformers checkpoint configured for model mode.

### Enable semantic retrieval and reranking

1. In **Answer settings**, choose **Enable semantic search**. Wait for the embeddings-ready status. Setup uses bundled weights when available or may download model files.
2. Select **Semantic search** or **Hybrid search**. Hybrid search combines keyword and semantic rankings with reciprocal rank fusion.
3. With the retrieval extra and a configured or detected checkpoint, select **Cross-encoder** under **Advanced settings**. It reranks eligible candidates. Reviewed answers and exact provision lookup may use dedicated paths.

![Answer settings showing embeddings ready and Hybrid search selected](docs/images/12-semantic-retrieval.png)

The semantic runtime uses pinned MiniLM checkpoints for [CUDA](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) and [CPU ONNX](https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx/tree/d13954661f83248295ba75c1ed411eef3b7b936e).

![Advanced settings showing Cross-encoder reranking selected](docs/images/15-reranker-selected.png)

### Connect an online provider or search the web

1. For an online model, choose **Online model**, select OpenAI, Anthropic, or Gemini, and enter an API key. Use **Test & list models** or enter a model ID. The provider bills the key owner.
2. To search the web, turn on **Search the web**. Use a LangSearch key or ask the operator to configure one. **Web search terms** can override the question sent to LangSearch.
3. Expect provider-generated text or separate web links. Online models receive the question, applicable recent context, and selected passages. Sharing retrieved upload excerpts requires explicit permission. Use **Clear key** to remove the key from the tab.

Screenshot pending: live online model and web search results using an approved demo account. [LangSearch API guide](https://docs.langsearch.com/reference/search-api-guide)

### Open the training workspace

1. Install the training extra, sign in, and open **Training**. Choose the synthetic contract-clause dataset or import compatible JSONL.
2. Choose an eligible installed base model and training settings. **Start fine-tuning** queues a local LoRA job. A completed job reports held-out loss before and after training, which measures dataset fit.
3. Use **Use in Chat** to select a completed adapter. Dataset imports and job artifacts are stored in the local workspace. A restart marks unfinished runs interrupted.

![Signed-in Training workspace with the synthetic dataset workflow](docs/images/13-training-workspace.png)

![Training form showing the synthetic dataset and local fine-tuning settings](docs/images/14-training-dataset.png)

Screenshot pending: completed training job and adapter selection in Chat. A full training run is To be confirmed.

## API reference

The browser uses a local JSON API. Start with `POST /api/session` and pass the returned token as `X-Workspace` on workspace requests. Profile routes use a session cookie. The table lists the principal routes. [Route definitions and request fields](app/web.py)

| Method and path | Purpose |
| --- | --- |
| `POST /api/session`, `DELETE /api/session` | Create or close a workspace session. |
| `POST /api/answer` | Submit a question, answer mode, retrieval strategy, and source scope. |
| `POST /api/documents` | Upload and index a document using multipart form data. |
| `GET /api/models`, `GET /api/model-loading` | Retrieve the model catalog or loading state. |
| `GET /api/retrieval/semantic`, `POST /api/retrieval/semantic` | Read status or start semantic setup. |
| `POST /api/profiles`, `POST /api/login`, `DELETE /api/login` | Register, sign in, or sign out. |
| `GET /api/history`, `POST /api/history/{identifier}/open` | List or reopen saved conversations. |
| `POST /api/providers/connection` | Check a provider connection and list models. |
| `GET /api/training`, `POST /api/training/jobs` | View the training workspace or queue a job. |

## Testing

```bash
uv pip install ".[test]"
uv run --no-project python -m pytest -q
uv run --no-project python evaluate.py
```

The audit passed 49 tests on Linux. The retrieval benchmark uses the sample corpus and placeholder labels. The [installed smoke script](tests/smoke_installed.py) is intended for a wheel installed outside the checkout. For an indexed running app, use the [answer-quality evaluator](evaluation/answer_quality.py) with a suitable `--url` and `--output`. The [holdout cases](evaluation/indian_law_holdout.json) provide a separate question set. Phrase checks support review and should be paired with reading the answers and checking their sources.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Page fails to connect | Confirm the server terminal is running and the browser port matches `--port`. |
| Source search prompts for a retrieval method | Select Keyword, Semantic, or Hybrid search, or enable web search. |
| Legal library is empty | Ingest a supported corpus, then restart the server. Use `--replace` only when rebuilding or replacing the existing index. |
| A scanned document has no searchable text | Verify Tesseract with `tesseract --version` and check source image quality. |
| A model is unavailable or cannot fit | Check the runtime, model files, and available RAM or VRAM. Reduce the requested output length if the prompt exceeds the model context window. |
| Semantic setup or reranking is unavailable | Check model files and the server logs. For reranking, verify that the retrieval extra and a complete checkpoint are available. |
| A large asset contains only a Git LFS pointer | Check Git LFS and the object sizes before fetching the needed files. |

## Roadmap

Current milestones, owners, and target dates are To be confirmed. Historical project notes identified a versioned legal corpus, multilingual retrieval and OCR, document comparison, and model benchmarking as future work. Production corpus coverage and full adapter evaluation remain open.

## Contributing, licence, and acknowledgements

**Contributing.** The maintainer’s contribution process and support channel are To be confirmed. The [test commands](#testing) and [architecture guide](docs/ARCHITECTURE.md) describe how to validate changes locally.

**Licence.** The project licence is To be confirmed. Dependency, model, dataset, and corpus terms are separate. Preserve applicable third-party notices when distributing a bundle. pypdfium2 is available under Apache-2.0 or BSD-3-Clause, and its upstream wheels include PDFium and third-party notices. [pypdfium2 licensing](https://github.com/pypdfium2-team/pypdfium2#licensing)

**Acknowledgements.** The initial project history credits the ChatLawyerAI and Gemini-based multimodal RAG prototypes. The [acquisition manifest](data/acquired_sources.json), [normalization report](data/legal/normalization_report.json), [source inventory](data/source_inventory.csv), and [checkpoint manifest](data/model_snapshots.json) record upstream sources and revisions. The [T01 audit](data/training/T01.audit.json) attributes the MIKE dataset to its publisher under CC BY 4.0 and documents the hold on factual fine-tuning. Reproduce the audit with `python -m training.audit data/training/local/T01.jsonl` when the pinned dataset is available. [Reviewed provisions](data/legal/reviewed_provisions.json)
