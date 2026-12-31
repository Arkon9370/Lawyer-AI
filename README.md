# Lawyer AI

Ask a question about Indian law in everyday words and read the section that answers it. Everything runs on your own computer: search, uploads, and an optional local language model.

![Demo: a theft question, its source, a law the library does not hold, a question about an uploaded lease, and a cited answer from a local model](docs/images/demo.gif)

**How well it works.** On 46 real questions from Law Stack Exchange, a section cited by the people who answered came first for 13 (28%) and was in the top five for 18 (39%). The original version managed 1 and 3. Use it to find where to start reading, not as the last word. [How this was measured, and what it does not show](#search-quality)

## Project status

Active development. Package version `0.1.0rc3`. Checked on Linux under WSL 2 with an NVIDIA RTX 4050 laptop GPU in December 2026.

| Feature | Status | What was checked |
| --- | --- | --- |
| Legal search | Works | Hybrid search is the default once its embeddings are ready. Scores are under [Search quality](#search-quality). |
| Uploads | Works | DOCX, TXT, PNG, and a scanned PDF through OCR, using synthetic files. Damaged, empty, oversized, and unsupported files are refused. |
| Local GGUF models | Works | Qwen3 4B (Q4_K_M) on the GPU, through the app. |
| Local Transformers models | Works for your own documents | SmolLM2 and Qwen2.5 0.5B misread the law in testing. With models under about 3B the app quotes the law and does not let the model explain it. |
| Checks on model drafts | Works, with limits | Catches missing sources, wrong figures, and text that drifts from the cited section. A local model also reads its own answer against the law: Qwen3 4B caught 12 of 12 plainly reversed statements, but it let through some answers that mix up two rules. |
| Profiles and history | Works | Sign-in, saved conversations, and isolation between profiles. |
| LoRA training | Runs, as a demonstration | Real 24-step runs on two small models matched the practice answers better, yet they scored 6 of 12 on the reading exam, which is no better than guessing. The app says so instead of calling them improved. |
| Online models and web search | Partly tested | OpenAI, Anthropic, Gemini, and LangSearch were contacted for real with an invalid key, and each error was explained correctly. Successful answers are tested with simulated services only, because no paid key was available. |
| Native Windows | Works | On Windows 11 with Python 3.13, 70 tests passed and one that needs PyTorch was skipped. The app started, prepared semantic search in 10 seconds, and answered questions about the law and an uploaded lease. |
| macOS | Not tested | The [test workflow](.github/workflows/tests.yml) covers macOS, Windows, and Linux once the repository is pushed. |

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
- [Search quality](#search-quality)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing, licence, and acknowledgements](#contributing-licence-and-acknowledgements)

## Overview

Lawyer AI helps a person working with Indian legal materials locate an indexed provision, read the supporting text, or find language in their own documents. It supports individual research from a browser connected to a loopback server. Source search returns the wording of the law. Local and online models can draft an explanation using retrieved material.

Coverage depends on the indexed corpus, its editions, and any uploaded text. The library holds the Constitution, the three 2023 criminal codes and the Acts they replaced, the Contract Act, the Consumer Protection Act, and a few sections of other Acts. For common topics it lacks, such as rent, divorce, or cheque bounce, the app names the missing law. Generated explanations can contain unsupported claims, and automated citation, amount, and duration checks cover only specific failure modes. Treat results as research material and check the original source before relying on an answer.

## Key features

- Search indexed legal materials by keyword, semantic similarity, or a hybrid of both. Everyday words such as “stolen” or “FIR” are matched to the words the statutes use. Filter the library by edition and open the full text of every source.
- Extract text from PDF, DOCX, TXT, JPEG, and PNG. Tesseract supplies OCR for scanned material. Upload retrieval is scoped to the current workspace.
- Draft answers with local Transformers or GGUF models, or connect to OpenAI, Anthropic, or Gemini. Each accepted draft shows the text of the law below it. LangSearch can return web results separately.
- Save conversations in a local profile. Browse available models and, with the training runtime installed, manage datasets and train local LoRA adapters.

## Screenshots

![Chat workspace with a question composer and answer settings](docs/images/01-chat-workspace.png)

Chat with the answer settings panel on the right. Screenshots use synthetic uploads at 1440 × 900. Workflow screenshots appear in the [user guide](#user-guide).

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
    Retrieve --> Result[Excerpt, checked draft, or refusal]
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

The browser selects retrieval, source scope, and answer mode for each request. The backend returns source wording, a checked draft, or a refusal. A small set of hand-written summaries can be switched on in Advanced settings and is off by default.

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

Install Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Use Git for checkout-based setup. Install [Git LFS](https://git-lfs.com/) before cloning, because the legal index is stored with it. OCR requires Tesseract on the system path. Base keyword search runs without GPU dependencies. Model, embedding, and training runtimes require additional packages and may require model downloads. Review checkpoint sizes before fetching large assets. [Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html)

## Installation and setup

1. Clone the repository with Git LFS installed, then open a terminal in its root directory.
2. Follow the commands for your platform. The steps were checked in a fresh virtual environment under WSL 2. The app was also run on native Windows 11. macOS has not been tested.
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
| Better ranking on an NVIDIA GPU, custom embeddings | `uv pip install ".[retrieval]"`, then `python -m rag.reranker` to download the reranker (about 600 MB) |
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

1. Start the app from the checkout. The legal index is included, so keyword search works at once.
2. In **Answer settings**, choose **Enable semantic search**. The first time, this downloads a 134 MB model. The app then switches to **Hybrid search**, and does so by itself on later starts.
3. Ask “What is the punishment for theft?” Expect Section 303 of the Bharatiya Nyaya Sanhita, including the punishment clause. Select a source button to read the full section.

![Theft question answered with the wording of Section 303](docs/images/02-legal-source-search.png)

![Opened source detail showing provenance and indexed wording](docs/images/03-source-passage.png)

### Search an uploaded document

1. Open **Documents** and select **Upload files**, or choose **Attach** in Chat. Use a TXT fixture containing “The tenancy agreement requires thirty calendar days of written termination notice.”
2. Confirm the file appears under uploads. In Chat, select **Source search** and **My uploads only**.
3. Ask about the termination notice in the document. Expect the matching wording with a source button for the uploaded file.

![Documents screen with the indexed demo legal library](docs/images/04-documents-library.png)

![Uploads view listing the synthetic lease](docs/images/05-document-upload.png)

![Chat result quoting the deposit clause of a synthetic lease](docs/images/06-document-answer.png)

### Save and reopen a conversation

1. Open **History**, then create or sign in to a local profile.
2. Ask a demo question in Chat. Return to **History** and select the saved conversation. Expect the displayed answer and previously cited excerpts to reopen.
3. Reattach files after switching conversations or reloading if you need to search them again.

![History screen with the local profile form and empty credential fields](docs/images/07-profile-sign-in.png)

![History view showing a saved synthetic conversation](docs/images/08-saved-history.png)

### Select and use a local model

1. Install the relevant runtime. Open **Models**, choose an installed compatible checkpoint, and select **Use model**. A download can be large. The model inventory reports size and estimated fit.
2. Ask a question that needs local generation. The local model selector reports loading and readiness. For written answers about the law, choose a model of about 3B or larger. **Qwen3 4B** in the catalogue downloads as one 2.5 GB file and needs the GGUF runtime. With a smaller model the app quotes the law and lets the model answer only from your own documents. If a draft fails the checks, the app shows the wording of the law instead.
3. For a basic check, set retrieval to **Off**, select a local model, and ask for the capital of France. Expect a model draft without indexed sources.

![Model catalog with installed checkpoints and hardware estimates](docs/images/09-model-catalog.png)

![Local answer settings showing that the selected model is ready](docs/images/10-local-model-ready.png)

![Cited answer from a local Qwen3 4B model with the text of the law below it](docs/images/11-local-model-answer.png)

The [SmolLM2-360M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) describes the default Transformers checkpoint configured for model mode.

### Enable semantic retrieval and reranking

1. In **Answer settings**, choose **Enable semantic search**. Wait for the embeddings-ready status. The first use downloads a 134 MB model. Embeddings for the included library ship with the repository.
2. Select **Semantic search** or **Hybrid search**. Hybrid search adds the keyword score to the semantic score, so a passage that is clearly the best match keeps its lead.
3. A reranker is optional and needs an NVIDIA GPU. It reads the question and each passage together, which helps with questions told as a story. Install the models extra, download it once (about 600 MB) with `python -m rag.reranker`, and restart the app. It is then on by default. Without a GPU it takes more than 20 seconds per question, so the app skips it.

![Answer settings showing embeddings ready and Hybrid search selected](docs/images/12-semantic-retrieval.png)

The semantic runtime uses a pinned revision of [BGE small v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), as safetensors on CUDA and as ONNX on a CPU. Uploaded documents are indexed clause by clause.

![Advanced settings showing Cross-encoder reranking selected](docs/images/15-reranker-selected.png)

### Connect an online provider or search the web

1. For an online model, choose **Online model**, select OpenAI, Anthropic, or Gemini, and enter an API key. Use **Test & list models** or enter a model ID. The provider bills the key owner.
2. To search the web, turn on **Search the web**. Use a LangSearch key or ask the operator to configure one. **Web search terms** can override the question sent to LangSearch.
3. Expect provider-generated text or separate web links. Online models receive the question, applicable recent context, and selected passages. Sharing retrieved upload excerpts requires explicit permission. Use **Clear key** to remove the key from the tab.

[LangSearch API guide](https://docs.langsearch.com/reference/search-api-guide)

### Open the training workspace

1. Install the training extra, sign in, and open **Training**. Choose the synthetic contract-clause dataset or import compatible JSONL.
2. Choose an eligible installed base model and training settings. **Start fine-tuning** queues a local LoRA job. A completed job reports held-out loss, which measures dataset fit. It also reports a reading exam taken before and after training: 12 yes-or-no questions about clauses the model never trained on. The app says so when a model reads clauses worse than its base, or no better than guessing.
3. Use **Use in Chat** to select a completed adapter. Dataset imports and job artifacts are stored in the local workspace. A restart marks unfinished runs interrupted.

![Signed-in Training workspace with the synthetic dataset workflow](docs/images/13-training-workspace.png)

![Training form showing the synthetic dataset and local fine-tuning settings](docs/images/14-training-dataset.png)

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

## Search quality

Each question goes through the app with no language model selected. A question counts as correct when a section that answers it is shown first, or among the first five. Hybrid search is the default. The reranker is optional and needs an NVIDIA GPU.

**Real questions from people.** 46 question titles from [Law Stack Exchange](https://law.stackexchange.com). The right section is one that a person cited in an answer there.

| 46 questions | Original | Now, keyword | Now, hybrid | Now, with reranker |
| --- | --- | --- | --- | --- |
| Right section first | 1 (2%) | 7 (15%) | **13 (28%)** | 12 (26%) |
| Right section in the top five | 3 (7%) | 9 (20%) | **18 (39%)** | 18 (39%) |
| Refused although the library has the answer | 26 | 20 | **4** | 3 |

**The law's own examples.** Many sections include an “Illustration”, a short story that shows the section at work. Each story is used as a question after its conclusion is removed, and the illustrations are removed from the searched text.

| 135 stories from 69 sections | Original | Now, keyword | Now, hybrid | Now, with reranker |
| --- | --- | --- | --- | --- |
| Right section first | 26 (19%) | 16 (12%) | **33 (24%)** | 46 (34%) |
| Right section in the top five | 49 (36%) | 28 (21%) | **59 (44%)** | 70 (52%) |
| Refused although the library has the answer | 6 | 74 | **3** | 2 |

“Original” is hybrid search at commit `8cd520e`.

**What to keep in mind**

- The search was finished before either test was opened. Afterwards two small fixes were made for problems found elsewhere: a closing “what can I do?” is ignored, and “fake” goods are matched to “spurious goods”. Both tests were scored again and no hybrid figure changed.
- No lawyer has checked the labels. In the first test, an AI agent copied them from the answers and mapped repealed sections to the current Acts. 30 of the 46 come from answers that were not marked as accepted.
- The labels are incomplete. For example, a question about section 354 of the Indian Penal Code counts as wrong when the app shows that section, because the label is its replacement in the new Act.
- Another 40 questions there have no labelled section in the library. The app refused 15 of them and showed its nearest sections for the rest, which may be of no use.
- On 80 [everyday questions written by an AI agent](evaluation/everyday_questions_sealed.json) the right section comes first for 56 and is in the top five for 68. That set was used for tuning, so those figures are flattering.

**Hand-written summaries.** The project contains some answers written by hand and matched by regular expressions. Several were written with the project's own test cases in view. They are off by default and are not used in any score above. On those older [test cases](evaluation/indian_law_cases.json), the expected section comes first for 10 of 14 without them and 14 of 14 with them.

**Model drafts.** With Qwen3 4B, 9 of 12 test questions gave a draft that passed the checks. The other three showed the wording of the law instead. An AI agent read the nine against the law. Six were sound. Three had a mistake: one offered compensation under a section that only sets a criminal penalty, one ran two exceptions to murder together, and one gave two different minimum sentences for an acid attack without saying when each applies. The app prints the law under every draft for this reason. This is a small check, not a benchmark.

Run it again:

```bash
uv run --no-project python -m evaluation.search_quality   # real questions
uv run --no-project python -m evaluation.illustrations    # the law's own examples; add --reranker with a GPU
```

## Testing

```bash
uv pip install ".[test]"
uv run --no-project python -m pytest -q
```

71 tests pass on Linux. They use small fixtures and need no model download. For a running app, the [answer-quality evaluator](evaluation/answer_quality.py) checks sources and key phrases. `evaluate.py` runs a demonstration on placeholder data. The [installed smoke script](tests/smoke_installed.py) is for a wheel installed outside the checkout.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Page fails to connect | Confirm the server terminal is running and the browser port matches `--port`. |
| Source search prompts for a retrieval method | Select Keyword, Semantic, or Hybrid search, or enable web search. |
| The app says the index is only a Git LFS placeholder | Run `git lfs install` and `git lfs pull`, then start the app again. |
| Legal library is empty | Check that Git LFS fetched `indexes/legal/legal_global.pkl`, or ingest a supported corpus, then restart the server. Use `--replace` only when rebuilding or replacing the existing index. |
| A scanned document has no searchable text | Verify Tesseract with `tesseract --version` and check source image quality. |
| A model is unavailable or cannot fit | Check the runtime, model files, and available RAM or VRAM. Reduce the requested output length if the prompt exceeds the model context window. |
| Semantic setup or reranking is unavailable | Check model files and the server logs. For reranking, run `python -m rag.reranker` and check that an NVIDIA GPU is available. |
| A large asset contains only a Git LFS pointer | Check Git LFS and the object sizes before fetching the needed files. |

## Roadmap

Next steps, in order of value:

1. Have a lawyer review the labels of the 46 real questions, and collect more questions from people.
2. Rewrite questions with the local model before searching. Real questions remain the weakest point.
3. Index more Acts, starting with rent, family, cheque, and traffic law.
4. Test on macOS, and with a live online provider.

## Contributing, licence, and acknowledgements

**Contributing.** Open an issue to report a wrong or missing section. The [test commands](#testing) and [architecture guide](docs/ARCHITECTURE.md) describe how to validate changes locally.

**Licence.** The code is available under the [MIT licence](LICENSE). The question titles in [human_questions.json](evaluation/human_questions.json) are by the Law Stack Exchange users named there, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Dependency, model, dataset, and corpus terms are separate. Preserve applicable third-party notices when distributing a bundle. pypdfium2 is available under Apache-2.0 or BSD-3-Clause, and its upstream wheels include PDFium and third-party notices. [pypdfium2 licensing](https://github.com/pypdfium2-team/pypdfium2#licensing)

**Acknowledgements.** The initial project history credits the ChatLawyerAI and Gemini-based multimodal RAG prototypes. The [acquisition manifest](data/acquired_sources.json), [normalization report](data/legal/normalization_report.json), [source inventory](data/source_inventory.csv), and [checkpoint manifest](data/model_snapshots.json) record upstream sources and revisions. The [T01 audit](data/training/T01.audit.json) attributes the MIKE dataset to its publisher under CC BY 4.0 and documents the hold on factual fine-tuning. Reproduce the audit with `python -m training.audit data/training/local/T01.jsonl` when the pinned dataset is available. [Reviewed provisions](data/legal/reviewed_provisions.json)
