# Lawyer AI - Local Indian Legal Advisory Assistant

**Status**: **Active Development** 
- hybrid RAG, QLoRA fine-tuning and local inference implemented.
- evaluation and production work ongoing.

A locally-run AI legal research assistant that fine-tunes LLaMA-3 on Indian law and grounds every answer in retrieved statutory text, so nothing you ask ever leaves your machine.

It was created by refactoring and merging two prior prototypes (`ChatLawyerAI` and a Gemini-based multimodal RAG demo) into a proper hybrid-RAG + fine-tuned-LLM architecture.

---

## Overview

**Lawyer AI** is an attempt to build a legal information assistant that:

1. Runs **entirely on your own machine** — no query, document, or conversation ever leaves your computer.
2. Is **fine-tuned specifically on Indian law**, not generic legal text from other jurisdictions.
3. **Grounds its answers in retrieved legal text** (RAG) instead of relying purely on what the model "remembers," which reduces hallucinated statutes and made-up section numbers.
4. Is upfront about what it is — an **informational tool**, not a lawyer, and never a substitute for one.


## Architecture

```
User Query
    │
    ▼
Query Router (LEGAL_FACT / DOCUMENT_QA / CASE_ANALYSIS / ...)
    │
    ├──────────────┬──────────────┐
    ▼              ▼              ▼
Legal RAG      User-Doc RAG    Case Memory
(global index) (session index) (recent turns +
    │              │             rolling summary +
    ▼              ▼             structured state)
 BM25 + Dense   BM25 + Dense
    │              │
    └──────┬───────┘
           ▼
   RRF Fusion + Reranker
           │
           ▼
    Context Builder
  (legal vs. user labeled)
           │
           ▼
   Legal Prompt Builder
           │
           ▼
  Local LLM (QLoRA / GGUF)
           │
    ┌──────┴──────┐
    ▼             ▼
Citation      Confidence /
Validator     Abstention
    │             │
    └──────┬──────┘
           ▼
    Structured Answer
    + Citations + Sources
```
---

## Tech Stack

- **Base Model:** [`meta-llama/Meta-Llama-3-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) (gated — requires HF access)
- **Fine-Tuning:** `peft` (QLoRA), `trl` (`SFTTrainer`)
- **Quantization:** `bitsandbytes` (NF4, 4-bit, double quant)
- **Retrieval:** `faiss-cpu`, `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Interface:** `gradio` (Blocks API)
- **Core ML:** `torch`, `transformers`, `accelerate`, `datasets`

---

## Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU VRAM | 8 GB | 16+ GB |
| RAM | 16 GB | 32 GB |
| Storage | 20 GB | 30 GB |
> **CPU-only inference is not currently recommended** — it will be very slow with the base 8B model.

---
## Setup

```bash
git clone [GITHUB REPO URL]
cd [GITHUB REPO FOLDER]
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> Requires Python 3.10+ and a CUDA-capable GPU for the fine-tuning and inference steps.

>LLaMA-3 is a gated model on Hugging Face. Before you can download it request access on the [official model page](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct). Once approved, authenticate locally:

```bash
huggingface-cli login
```

```bash
python ingest.py --legal-corpus data/legal/*.json                     # Index the legal corpus (see `core/schemas.py: LegalDocumentMeta`)
python ingest.py --user-docs path/to/contract.pdf --session case_001  # Index a user document into a session
python evaluate.py --corpus data/legal/sample_corpus.json \           #Run retrieval evaluation
                    --benchmark data/training/retrieval_benchmark.sample.json
```
```bash
python serve.py           # Launch the local UI
python train.py           # For fine tuning the model 
```
Requires a downloadable base model (default: `meta-llama/Meta-Llama-3-8B-Instruct`,
gated — needs `huggingface-cli login`) and, ideally, GPU + `bitsandbytes` for
4-bit inference. For CPU-only machines, set `model.gguf_path` in
`configs/default.yaml` to a local GGUF file and install `llama-cpp-python`.

---

## Privacy

- `serve.py` defaults to `server_name=127.0.0.1`, `share=False` — no public
  tunnel, no external API calls for inference, embeddings, or OCR.
- User documents are indexed into a **session-scoped** index
  (`indexes/user/<session>.pkl`) and are never merged into the global legal
  index.

---

## Roadmap for the future (not yet implemented)

- Real, verified, versioned Indian legal corpus (Constitution, BNS/BNSS/BSA,
  major Central Acts, judgments) with provenance and a corpus-update pipeline
- Actual QLoRA fine-tuning run on a real legal instruction dataset, plus
  reported (not assumed) before/after ablation numbers
- Document comparison feature (structured clause-level diff, not just two
  retrieval calls)
- DPO pass for citation/uncertainty behavior, after the above is stable
- Learned query classifier if regex routing proves insufficient
- Multilingual OCR/retrieval for regional-language documents
- CPU/GGUF path benchmarking

