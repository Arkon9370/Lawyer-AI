# Architecture

## Purpose

This guide describes the components, data flows, storage, and deployment of Lawyer AI. For setup and user workflows, see the [README](../README.md).

## Table of contents

- [Components](#components)
- [Data flow](#data-flow)
- [Storage](#storage)
- [Design decisions](#design-decisions)
- [Deployment](#deployment)
- [Limitations](#limitations)
- [Related documents](#related-documents)

## Components

| Component | Responsibility |
| --- | --- |
| [Browser client](../app/static/) | Renders Chat, History, Documents, Models, and Training. Collects per-request answer settings. |
| [FastAPI application](../app/web.py) | Serves assets, validates requests, manages workspace and profile sessions, and coordinates retrieval and inference. |
| [Research pipeline](../core/pipeline.py) | Resolves legal references and editions, retrieves passages, chooses an answer path, and checks generated citations and selected numeric claims. |
| [Retrieval](../rag/) | Runs BM25, semantic search, reciprocal rank fusion for hybrid search, and optional cross-encoder reranking. |
| [Model runtimes](../models/) | Loads local Transformers and GGUF models, manages checkpoint selection, and calls supported online providers. |
| [Documents](../documents/) and [ingestion](../ingest.py) | Extract text and build the legal or session indexes. |
| [History](../memory/history.py) and [training](../training/) | Store signed-in conversations and manage datasets, job state, and adapter artifacts. |

## Data flow

1. Ingestion turns corpus records into searchable chunks with provenance and saves the legal index. The [sample corpus](../data/legal/sample_corpus.json) shows the record format. The local official corpus can be rebuilt with `python -m legal.normalize_official` and ingested together with the [reviewed provisions](../data/legal/reviewed_provisions.json).
2. An upload is extracted and chunked into an in-memory workspace index. OCR uses Tesseract when scanned material needs text recognition. Legal and upload retrieval can be selected independently or combined.
3. The answer route applies the requested scope and edition filters. Exact legal references and reviewed questions can take dedicated lookup paths. Broader searches use keyword, dense, or fused rankings, with optional reranking.
4. The pipeline returns reviewed wording, excerpts, a model draft, or an abstention. Grounded drafts can fall back to indexed wording when citation, duration, or monetary checks fail. With retrieval off, model drafts are generated without indexed passages.
5. For signed-in profiles, the app saves the display result and history. LangSearch results can appear independently of the selected answer mode.

The [README architecture section](../README.md#architecture) shows the system, data flow, request sequence, and database diagrams.

## Storage

| Storage | Contents and lifetime |
| --- | --- |
| Legal index | Local pickle snapshot under the configured index directory. Ingestion can replace or update it. Load only index files that you generated or control. |
| Workspace memory | Uploaded chunks, retrieved upload embeddings, and session state. Refreshing or switching chats can require reattaching files. |
| SQLite history | Profiles, password hashes, login token hashes, conversations, turns, and application settings. Saved turns include displayed excerpts. |
| Model and embedding storage | Installed weights, metadata, and cached embeddings. See the [checkpoint manifest](../data/model_snapshots.json). |
| Training storage | Profile-scoped datasets, job records, and adapters under the configured workspace. Unfinished runs are reported as interrupted following a restart. |

## Design decisions

- The loopback-only service limits the default deployment to a local machine. The server rejects non-loopback bind settings and public sharing.
- Keyword search and model runtimes can be used independently. The base search path requires no model download. Local inference, semantic setup, and training use additional runtimes or artifacts.
- Local generation loads lazily when a request needs it. The browser polls loading status for the selected model.
- Online requests use credentials supplied for the requested provider. The browser keeps the online-model key in the active tab. The online request can include applicable conversation context and selected sources. Retrieved upload excerpts require explicit opt-in.
- Web search sends the question or explicit search terms to LangSearch and returns links separately. The [web search module](../rag/web_search.py) contains the request and error handling.

## Deployment

Run from a checkout with the declared dependencies or install the wheel to a Python environment. Uvicorn serves the loopback application. The installed package resolves its workspace through the platform user-data directory unless overridden. Use a separate demo workspace to test ingestion and search without affecting an existing index.

The source distribution excludes the local acquired PDFs, model weights, and generated index. Git LFS tracks selected large artifacts in the repository. Use the [source inventory](../data/source_inventory.csv), [acquisition manifest](../data/acquired_sources.json), and [normalization report](../data/legal/normalization_report.json) when selecting or refreshing material. Distribution permissions and a production refresh schedule are To be confirmed.

## Limitations

- The corpus defines search coverage. Edition filters help choose candidate texts. Applicability to specific facts depends on the source, dates, jurisdiction, and legal context.
- A verified citation does not establish that every claim follows from a passage. Review substantive answers against the original material.
- Model and training capacity depend on available memory, platform, and installed runtimes. Full-platform performance benchmarks are To be confirmed.
- The current deployment targets one local machine. A supported container or remote multi-user deployment is To be confirmed.

## Related documents

- [README](../README.md)
- [Default configuration](../configs/default.yaml)
- [Sample corpus](../data/legal/sample_corpus.json)
- [Reviewed provisions](../data/legal/reviewed_provisions.json)
- [Dataset audit](../data/training/T01.audit.json)
- [Answer-quality evaluator](../evaluation/answer_quality.py)
