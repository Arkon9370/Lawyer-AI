FROM python:3.12.16-slim-trixie AS dependencies

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN python -m venv "$VIRTUAL_ENV"
COPY docker/requirements-cpu.txt /tmp/requirements-cpu.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-cpu.txt

FROM dependencies AS package
WORKDIR /build
RUN pip install --no-cache-dir --only-binary=:all: setuptools==83.0.0
COPY pyproject.toml README.md serve.py ingest.py evaluate.py ./
COPY app ./app
COPY core ./core
COPY documents ./documents
COPY evaluation ./evaluation
COPY legal ./legal
COPY memory ./memory
COPY models ./models
COPY rag ./rag
COPY safety ./safety
COPY training ./training
RUN pip wheel --no-cache-dir --no-deps --no-build-isolation --wheel-dir /tmp/wheels .
FROM python:3.12.16-slim-trixie AS runtime
ENV VIRTUAL_ENV=/opt/venv \
    HOME=/workspace \
    AI_LAWYER_HOME=/workspace \
    HF_HOME=/workspace/cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:$PATH"
RUN apt-get update && \
    tesseract_version="$(apt-cache policy tesseract-ocr | awk '/Candidate:/ {print $2}')" && \
    case "$tesseract_version" in 5.5.0-*) ;; *) echo "Expected Tesseract 5.5.0" >&2; exit 1;; esac && \
    apt-get install -y --no-install-recommends socat libgomp1 "tesseract-ocr=$tesseract_version" \
        tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-osd && \
    rm -rf /var/lib/apt/lists/*
COPY --from=dependencies /opt/venv /opt/venv
RUN --mount=type=bind,from=package,source=/tmp/wheels,target=/tmp/wheels \
    pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && pip check
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/lawyer-ai-container
ARG APP_UID=1000
ARG APP_GID=1000
RUN install -d -o "$APP_UID" -g "$APP_GID" /workspace
WORKDIR /workspace
EXPOSE 7860
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4).close()"]
ENTRYPOINT ["lawyer-ai-container"]

FROM runtime AS cpu-models
COPY docker/requirements-cpu-models.txt /tmp/requirements-cpu-models.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-cpu-models.txt && \
    pip check && rm /tmp/requirements-cpu-models.txt
USER ${APP_UID}:${APP_GID}

FROM runtime AS gpu
COPY docker/requirements-gpu.txt /tmp/requirements-gpu.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-gpu.txt && \
    pip check && rm /tmp/requirements-gpu.txt
ENV LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/wsl/lib:/opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib"
USER ${APP_UID}:${APP_GID}

FROM runtime AS test
COPY docker/requirements-test.txt /tmp/requirements-test.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-test.txt && \
    pip check && rm /tmp/requirements-test.txt
USER ${APP_UID}:${APP_GID}

FROM runtime AS cpu
USER ${APP_UID}:${APP_GID}
