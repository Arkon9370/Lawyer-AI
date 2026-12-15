# Run Lawyer AI with Docker

## Prerequisites

Install Docker Engine or Docker Desktop with Linux containers and the Compose plugin. Run the commands from the repository root. The default image uses Python 3.12.16 on Debian Trixie and runs keyword search, document OCR, local profiles, and saved history. Semantic retrieval can use an existing CPU ONNX checkpoint or download it on demand. Model generation, cross-encoder reranking, and training require an optional model runtime. External model APIs still require their own credentials.

On NVIDIA hosts, the GPU configuration also requires a compatible NVIDIA driver and the NVIDIA Container Toolkit. The GPU configuration targets Linux x86-64 with CUDA 13.2 PyTorch wheels. Container GPU access and model fit are separate checks.

## Build and start

1. Optionally copy [.env.example](../.env.example) to `.env` and set the host port or workspace path. The defaults work without a `.env` file.
2. Build and start the CPU service.

   ```bash
   docker compose build
   docker compose up -d --wait
   ```

3. Open [Lawyer AI on port 7860](http://127.0.0.1:7860/), or use the port set in `LAWYER_PORT`. Use the browser on the Docker host or its local desktop. The port is published on host loopback. Inside the container, a TCP relay forwards traffic to the app's loopback listener and preserves browser request headers.

The health check requests the homepage through the same container port that Compose publishes.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LAWYER_PORT` | `7860` | Port published on host loopback. |
| `LAWYER_WORKSPACE` | Compose named volume | Set to an absolute host directory to use a bind mount at `/workspace`. |
| `APP_UID`, `APP_GID` | `1000`, `1000` | Build-time runtime user and group IDs. For a bind mount, use IDs with write access to the chosen directory. |
| `HF_HUB_OFFLINE` | `0` | Set to `1` to restrict Hugging Face Hub access to local files. |
| `LANGSEARCH_API_KEY` | Empty | Optional LangSearch key supplied at runtime. |
| `LAWYER_BUILD_TARGET`, `LAWYER_IMAGE_TAG` | `cpu`, `cpu` | Set both to `cpu-models` to select the optional CPU model image. |
| `LAWYER_GPU_IMAGE_TAG` | `gpu` | Image tag used by the GPU overlay. |

Mount or place the app's optional configuration at `/workspace/config.yaml`. Use container paths there, or paths relative to that file. The container sets `AI_LAWYER_HOME=/workspace` and `HF_HOME=/workspace/cache/huggingface`. Keep the app's server address on loopback and `share: false`. Supply provider keys in the browser or the supported runtime environment. The build context excludes local environment files and secrets.

## Workspace, data, and models

The Docker image contains application code, static assets, and runtime dependencies. The workspace contains data and state outside the image.

| Workspace path | Contents |
| --- | --- |
| `data/` | Corpus files, training dataset metadata and imports. |
| `indexes/` | Indexed legal material. |
| `conversations/` | SQLite history and profile state. |
| `models_store/` | Imported GGUF files or Transformers model directories, pinned checkpoint hierarchy, embedding cache, and training artifacts. |
| `cache/huggingface/` | Hugging Face cache for downloaded models and associated files. |

The named volume starts empty. For a bind mount, create the directory yourself and grant the configured UID/GID write access before starting the app. Rebuild the image after changing the UID or GID. For an existing named volume, make sure its current ownership matches the selected IDs. Use a dedicated workspace when testing and avoid running two servers against the same workspace.

To try the demo, set `LAWYER_WORKSPACE` to a writable host directory, create its `data/legal` subdirectory, and copy [the three demo records](../data/legal/sample_corpus.json) there. Index the records with the existing CLI and restart the service.

```bash
docker compose run --rm --no-deps lawyer-ai ingest --legal-corpus /workspace/data/legal/sample_corpus.json
docker compose restart lawyer-ai
```

In Chat, select **Source search**, **Keyword search**, and **Legal library only**. Ask about Section 318 of the BNS. The demo excerpt should appear with a demo-marked source. For your own legal data, point ingestion to a compatible corpus inside the workspace. Use only indexes you generated or control.

To reuse existing checkpoints without another download, make them available under `models_store/` in the same layout the app expects. A configured Transformers snapshot can also be selected through `model.base_model` in `config.yaml`. A configured GGUF file uses `model.gguf_path` and requires a compatible llama-cpp-python build.

For a separate checkpoint directory, use a local Compose override to mount it directly. The rest of the workspace stays writable for caches, history, and job outputs.

```yaml
services:
  lawyer-ai:
    volumes:
      - type: bind
        source: /absolute/path/to/checkpoints
        target: /workspace/models_store/checkpoints
        read_only: true
```

For example, save that override as `compose.local.yaml` and start with `docker compose -f compose.yaml -f compose.local.yaml up -d --wait`. On WSL 2, use absolute paths from the Linux shell running Docker Compose.

## CPU and GPU images

The default CPU image provides the base app. The optional `cpu-models` target adds CPU Transformers, reranking, and LoRA dependencies. It uses the published Linux x86-64 CPU build of the audited PyTorch release. The optional GPU image uses the audited CUDA build and includes the corresponding Linux x86-64 llama-cpp-python wheel. The optional CPU model target does not include a GGUF runtime.

Both model-runtime builds may download more than 500 MB. Choose one after checking bandwidth and space. Model weights use additional disk space.

For the optional CPU model target, set these in `.env`, then run the regular build and start commands.

```dotenv
LAWYER_BUILD_TARGET=cpu-models
LAWYER_IMAGE_TAG=cpu-models
```

For the GPU target, pass both Compose files to each command.

```bash
docker compose -f compose.yaml -f compose.gpu.yaml build
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait
docker compose -f compose.yaml -f compose.gpu.yaml exec lawyer-ai python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available()'
```

## Stop, restart, and inspect

```bash
docker compose ps
docker compose logs -f lawyer-ai
docker compose restart lawyer-ai
docker compose stop
docker image inspect lawyer-ai:cpu --format '{{.Size}}'
```

Stopping or restarting the service preserves its workspace. Uploaded document text is session-scoped, so reattach files after restarting when needed. Signed-in history persists in SQLite.

## Image size and verification

Docker reported the built `lawyer-ai:cpu` image at about 703 MB on Linux x86-64 under WSL 2. The amd64 Python base layers total about 43 MB compressed. The build cache and mounted workspace are accounted for separately.

Verification passed for all 49 repository tests, the installed-package smoke test with PNG and mixed-PDF OCR, and offline ONNX embeddings with a mounted checkpoint. The Compose service became healthy as UID/GID 1000:1000. The indexed corpus and signed-in history survived a restart. This build uses Python 3.12.16, SQLite 3.46.1, and Tesseract 5.5.0. The optional CPU model and GPU images were not built in this verification pass.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Port is busy | Set `LAWYER_PORT` to an unused port and recreate the service. Use the same port in the browser. |
| Container is unhealthy | Check `docker compose logs lawyer-ai` for startup, permission, index, or configuration errors. |
| The app cannot write SQLite or downloads | Check ownership of the workspace and the configured UID/GID. Keep the workspace writable by the runtime user. |
| Legal library is empty | Ingest a corpus or mount an existing compatible index, then restart. |
| Semantic setup cannot find weights | Check the checkpoint layout or Hub cache. For a first download, verify internet access and the offline setting. |
| Model is not selectable | Confirm the required runtime is installed and the checkpoint and config are present. Check available RAM or VRAM. |
| CUDA is unavailable in the GPU configuration | Check Compose's merged config, host driver, NVIDIA toolkit, and the in-container PyTorch check above. |
| A model or index file is unexpectedly small | Check for a Git LFS pointer and the expected artifact size before fetching it. |

For non-Docker setup and normal app workflows, see the [README](../README.md).
