FROM python:3.11-slim

# ffmpeg: audio/video normalisation; libgl/glib: Docling's layout + OCR models; espeak-ng: local TTS
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg espeak-ng libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY . .
RUN pip install --no-cache-dir -e ".[dev]"

# Pre-download models into the image so the first request isn't a 2 GB download.
ENV HF_HOME=/models/hf
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5'); S('clip-ViT-B-32')" \
 && python -c "from faster_whisper import WhisperModel as W; W('small', compute_type='int8'); W('base.en', compute_type='int8')"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
