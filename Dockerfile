FROM python:3.12-slim

# ffmpeg: audio/video normalisation; libgl/glib: Docling layout + OCR; espeak-ng: local TTS; curl: healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg espeak-ng libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

ENV HF_HOME=/models/hf \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv
COPY pyproject.toml ./
COPY app ./app
COPY eval ./eval
COPY alembic.ini ./
COPY alembic ./alembic
COPY web ./web
RUN pip install --no-cache-dir .

# Pre-download embedding and STT models into the image so first requests stay fast.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5'); S('clip-ViT-B-32')" \
 && python -c "from faster_whisper import WhisperModel as W; W('small', compute_type='int8'); W('base.en', compute_type='int8')"

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
 && mkdir -p /srv/data /models/hf \
 && chown -R appuser:appuser /srv/data /models/hf
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
