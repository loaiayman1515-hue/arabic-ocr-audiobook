# API image. Model weights and data are NOT baked in: mount a volume at /data and (for local GPU
# models) a Hugging Face cache at /models, or use OCR_PROVIDER=remote_http.
#   docker build -t arabic-ocr-api .                                  # CPU, no ML extras
#   docker build -t arabic-ocr-api:gpu --build-arg EXTRAS="ocr-gpu,tts-mms" .
FROM python:3.13-slim

ARG EXTRAS=""
ARG INSTALL_TESSERACT=false

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data HF_HOME=/models PIPELINE_CONFIG_PATH=/app/configs/pipeline.yaml \
    MODELS_REGISTRY_PATH=/app/configs/models.yaml

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && if [ "$INSTALL_TESSERACT" = "true" ]; then apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-ara; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --upgrade pip && \
    if [ -n "$EXTRAS" ]; then pip install ".[${EXTRAS}]"; else pip install .; fi

RUN useradd --create-home --uid 10001 app && mkdir -p /data /models && chown -R app /data /models
USER app
VOLUME ["/data", "/models"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health').status==200 else 1)"
CMD ["uvicorn", "arabic_ocr.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
