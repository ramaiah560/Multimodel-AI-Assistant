# Multimodal AI Assistant

One assistant that takes **text, images, PDFs (with charts and tables) and voice** and answers
questions across all of them together, by text or voice, with citations to a **page number,
timestamp or image thumbnail**.

Example use: *"Ask questions about a lecture"*: upload the slides PDF, the recording and
photos of the whiteboard, then ask *"What did the professor say about the chart on slide 14?"*.
The answer can draw on a slide, a transcript line and a photo at once.
The same code works as an **invoice and receipt assistant**; only the caption prompt changes.

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph Inputs
      U[User inputs<br/>text · image · PDF · voice]
    end
    U --> R[Modality router<br/>magic-byte type · size · safety]
    R --> S3[(Object storage<br/>S3 / MinIO raw files)]
    R --> PG[(Postgres<br/>sources · chunks)]
    R -->|enqueue| Q[[Redis / RQ]]

    Q --> W{{Ingestion worker}}
    W --> STT[Speech to text<br/>faster-whisper]
    W --> DOC[Document parser<br/>Docling: text · tables · figures · OCR]
    W --> VIS[Vision model<br/>captions for charts, photos, slides]
    DOC -- figures / pages --> VIS

    STT --> IDX
    DOC --> IDX
    VIS --> IDX
    subgraph IDX[Multimodal index · Qdrant]
      T[(text_chunks<br/>bge text vectors)]
      I[(image_vectors<br/>CLIP vectors)]
    end

    Ask[Question<br/>text / voice / + image] --> QP[Query pipeline]
    QP --> T & I
    QP --> LLM[Multimodal LLM<br/>GPT-4o · Claude · Qwen-VL]
    S3 -- top 1-3 real images --> LLM
    LLM --> Resp[Response<br/>text + citations · voice]
```

**The key idea:** every input becomes **text or vectors** in one index before the model
reasons. A figure is stored twice and linked by `chunk_id`: its **caption** goes in the text
index, so it can be found by meaning, and its **pixels** go in the CLIP index, so it can be
found by appearance. Retrieval can therefore return a slide, a transcript window and a
photo together, and the LLM then sees the **actual images** rather than only their captions.

### Layering

| Layer | Package | Responsibility |
|---|---|---|
| API | `app/api` | FastAPI: upload, query (JSON + SSE), voice WebSocket, auth stub |
| Router | `app/core/router.py` | Detects type from magic bytes, enforces size/safety limits, picks a processor |
| Storage | `app/storage` | S3/MinIO raw + derived images; Postgres metadata and chunk table |
| Ingestion | `app/ingestion` | Per-modality processors → `ChunkDraft`s → caption → embed → index |
| Embeddings | `app/embeddings` | bge text embedder; CLIP shared text/image embedder |
| Index | `app/index` | Qdrant: `text_chunks` + `image_vectors`, filtered by owner/source |
| Retrieval | `app/retrieval` | Hybrid search over both indexes, Reciprocal Rank Fusion |
| LLM | `app/llm` | Provider-neutral multimodal parts; OpenAI, OpenAI-compatible (vLLM/Qwen-VL), Anthropic |
| Query | `app/query` | Prompt assembly, answer/stream, citation extraction |
| Speech | `app/speech` | faster-whisper STT (ingest + realtime); streaming TTS (OpenAI / Piper / ElevenLabs) |
| Voice | `app/voice` | Endpointing, sentence buffering, concurrent LLM→TTS streaming over WebSocket |
| Workers | `app/workers` | RQ queue + task entrypoints |
| Eval | `eval/` | QA accuracy per modality, OCR/table accuracy, WER, latency |

```
multimodal-assistant/
├── app/
│   ├── main.py                    FastAPI app + lifespan (tables, bucket)
│   ├── config.py                  all settings (env-overridable)
│   ├── api/        deps.py · routes_sources.py · routes_query.py
│   ├── core/       schemas.py · router.py · hits.py · images.py · timing.py
│   ├── storage/    object_store.py · db.py
│   ├── ingestion/  processors.py · chunking.py · captioner.py · pipeline.py
│   ├── embeddings/ models.py
│   ├── index/      qdrant_store.py
│   ├── retrieval/  retriever.py · fusion.py
│   ├── llm/        base.py · providers.py
│   ├── query/      pipeline.py · prompts.py · citations.py
│   ├── speech/     stt.py · tts.py
│   ├── voice/      session.py · streaming.py
│   └── workers/    queue.py · tasks.py
├── eval/           run_eval.py · metrics.py · judge.py · *.example.jsonl
├── tests/          36 unit tests (router, chunking, fusion, citations, voice, metrics, query)
├── web/index.html  voice-loop test client
├── docker-compose.yml · Dockerfile · pyproject.toml · .env.example
```

---

## 2. Pipelines

### 2.1 Ingestion (per modality) — `app/ingestion/pipeline.py`

| Step | What happens | Code |
|---|---|---|
| 1 | Route by magic bytes (the client's extension is not trusted). Stream the upload, **SHA-256** it, dedupe per owner, store raw at `raw/{owner}/{sha}` in S3/MinIO, write the `sources` row (type, owner, hash, status), and enqueue a job. Returns `202` immediately. | `routes_sources.upload` |
| 2 | **Audio/video**: ffmpeg → 16 kHz mono → faster-whisper with VAD → segments grouped into **30–60 s windows**, preferring sentence ends, each with `t_start/t_end`. | `processors.process_audio`, `chunking.chunk_segments` |
| 3 | **PDF**: Docling with OCR and TableFormer → prose chunked **per page**, so every chunk has one page to cite; **tables as Markdown**; **figure crops** and optionally **whole page renders** (useful for slides) go to the vision step. | `processors.process_pdf` |
| 4 | **Images and figures**: store the PNG and a thumbnail, have the vision LLM write a **detailed retrieval caption** (verbatim text, chart axes/series/values, receipt line items), and **CLIP-embed** the pixels. | `captioner.py`, `pipeline._enrich_images` |
| 5 | Persist chunks in Postgres, then index in **Qdrant**: all text (prose, tables, transcripts, captions) → `text_chunks`; all images → `image_vectors`. Both are linked by `source_id` and `chunk_id`, and payloads carry `owner/page/t_start/object_key`. | `pipeline._persist`, `pipeline._index` |

The pipeline is **idempotent**: a re-run deletes the source's old vectors, derived images and
chunks first. `POST /v1/sources/{id}/reindex` uses this after a model or prompt change.
On failure the error is written to `sources.error`, and RQ retries twice.

### 2.2 Query — `app/query/pipeline.py`

1. **Input**: the question arrives as text, or as voice that Whisper transcribes, and may include an image.
2. **Retrieve from both indexes** (`retrieval/retriever.py`):
   - question → bge → `text_chunks` (top-k text context, captions included)
   - question → CLIP text tower → `image_vectors`
   - user image (if any) → CLIP image tower → `image_vectors`
   - The image candidates are fused with **RRF**, weighting user-image matches and caption matches higher, and the **top 1–3 distinct images** are kept.
3. **Prompt**: numbered text sources `[S1..]`, then each real image preceded by its label `[I1..]`, then the user's image, then the question. The images are pulled from S3 and downscaled to 1568 px.
4. **Answer with citations**: the model must cite inline. `query/citations.py` maps the markers to
   `Citation{page, timestamp "12:34", thumbnail_url (presigned), snippet}` and drops any marker that doesn't match a source.

Every response includes `timings_ms` per stage (`stt`, `retrieve`, `load_images`, `llm`,
`first_token`, `tts`, `total`), which feeds the latency eval directly.

### 2.3 Voice loop (stretch) — `app/voice/session.py`

```
mic PCM16 16k ──► Endpointer (VAD, 600 ms silence) ──► realtime Whisper (base.en, beam 1)
     ──► QueryPipeline.stream()  ──tokens──► SentenceBuffer ──sentences──► TTS.stream() ──► speaker
                       (thread)          concurrent asyncio tasks          (thread)
```

- **The LLM and TTS run concurrently.** Sentence 1 is being spoken while sentence 2 is still being generated.
- Every TTS engine yields **raw PCM chunks**, and the client plays them as they arrive.
- **Barge-in**: a new utterance or `{"type":"interrupt"}` cancels the current turn.
- Citation markers are removed before speech and sent as a separate `citations` event.

Latency budget for **< 2 s from end of speech to first audio**:

| Stage | Target |
|---|---|
| Endpointing (silence window) | 600 ms (lower it, or use push-to-talk with `flush`) |
| STT, base.en int8, ~5 s utterance | 150–300 ms (GPU: < 100 ms) |
| Retrieval (2–3 Qdrant queries + embeds) | 50–150 ms |
| LLM time to first token | 300–600 ms |
| First sentence buffered + TTS first byte | 200–400 ms |
| **Total** | **≈ 1.3–2.0 s** |

To trim further: in voice mode, skip images (text-only context), use Silero VAD with a 300 ms window, and use the Piper TTS engine on the same box.

---

## 3. Data model

**Postgres**

```
sources(id, owner, filename, modality, mime, sha256, size_bytes, object_key,
        status[pending|processing|ready|failed], error, meta{pages,duration_s,language,chunks},
        created_at, updated_at)          UNIQUE(owner, sha256)
chunks (id, source_id→sources, seq, kind[text|table|transcript|figure|page|image],
        text, page, t_start, t_end, object_key, meta{table_md, source_caption})
```

**Qdrant**: the point id is the chunk id in both collections, with payload indexes on `owner`, `source_id` and `kind`.

**S3**: `raw/{owner}/{sha[:2]}/{sha}`, `derived/{source_id}/{chunk_id}.png`, `.thumb.jpg`.

---

## 4. API

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/sources` | multipart `file` → `202 {source_id, modality, status, duplicate}` |
| GET | `/v1/sources` · `/v1/sources/{id}` | status, error, chunk count |
| POST | `/v1/sources/{id}/reindex` | re-run ingestion |
| DELETE | `/v1/sources/{id}` | removes vectors, derived images, raw file, rows |
| POST | `/v1/query` | multipart: `question` and/or `audio`, optional `image`, `source_ids`, `speak` → answer + citations (+ WAV) |
| POST | `/v1/query/stream` | same inputs, Server-Sent Events: `question`, `token`…, `citations`, `done` |
| WS | `/v1/voice?user=` | voice loop (protocol in `voice/session.py`) |

Every request is scoped by `owner` (the `X-User-Id` header for now; replace it with JWT/OIDC in `api/deps.py`).

```bash
curl -F file=@lecture3.pdf -H 'X-User-Id: me' localhost:8000/v1/sources
curl -F file=@lecture3.mp4 -H 'X-User-Id: me' localhost:8000/v1/sources
curl -F file=@whiteboard.jpg -H 'X-User-Id: me' localhost:8000/v1/sources
curl -F question='Where does validation loss stop improving, and what did he say about it?' \
     -H 'X-User-Id: me' localhost:8000/v1/query
```

---

## 5. Run it

```bash
cp .env.example .env            # add OPENAI_API_KEY (or switch provider)
docker compose up --build       # postgres, minio, qdrant, redis, api, 2 workers
open http://localhost:8000      # voice test client;  /docs for the API
```

Local development without Docker for the app: start the four infrastructure services with `docker compose up postgres minio qdrant redis`, then
`pip install -e ".[dev]"`, `uvicorn app.main:app --reload`, and `rq worker ingest`.
Set `INGEST_INLINE=true` to skip the worker. Run the tests with `pytest`; they need no models or services.

**Swapping models** is configuration only:

| Concern | Default | Alternatives |
|---|---|---|
| Answer LLM | `gpt-4o` | `anthropic` / Claude; `openai_compatible` + vLLM serving Qwen2.5-VL (self-hosted, see compose) |
| Captions | `gpt-4o-mini` | any vision provider above |
| Text embeddings | `BAAI/bge-small-en-v1.5` | bge-m3 (multilingual), any sentence-transformers model |
| Image embeddings | CLIP ViT-B/32 | SigLIP (better zero-shot), via an open_clip adapter in `embeddings/models.py` |
| STT | faster-whisper `small` / `base.en` | `large-v3` on GPU for ingest |
| TTS | OpenAI `gpt-4o-mini-tts` | Piper (local, free), ElevenLabs (most natural) |

---

## 6. Evaluation — `eval/`

| What | Data | Metric | Command |
|---|---|---|---|
| Answer accuracy per modality | **60 questions**: 12 each for text, table, chart, image, audio (`questions.example.jsonl` shows the schema, including image- and voice-asked questions) | numeric match (±2 %) or LLM judge → accuracy per modality and overall; citation hit-rate | `python -m eval.run_eval qa` |
| OCR + table extraction | **20 hand-labelled pages** (gold text + gold Markdown tables) | CER/WER for text; table cell-F1 (position-aware), content-F1, shape match, table recall | `python -m eval.run_eval ocr` |
| Speech recognition | **10 audio clips** with verbatim references | corpus WER, real-time factor | `python -m eval.run_eval wer` |
| Latency | the QA run + spoken clips | end-to-end p50/p95 per modality, per-stage p50 from `timings_ms`, voice time-to-first-audio and % under 2 s | `qa` and `python -m eval.run_eval voice` |

Results are written to `eval/results/*.jsonl` and `*.summary.json`, so runs can be compared
after each change to a model, prompt or chunk size.

Labelling tips: split chart questions into **read-a-value** and **trend** questions; for image questions, mix whiteboard OCR with questions that need *visual* understanding. Include a few unanswerable questions, where the correct behaviour is to say the material doesn't cover it.

---

## 7. Design decisions

- **Captions + CLIP, not just one of them.** Captions make charts searchable by meaning (*"Q3 revenue"*); CLIP finds images by appearance and handles image-as-query. The LLM then gets the real pixels, so it can read values a caption missed.
- **Page-scoped and time-scoped chunks.** Each chunk has exactly one page or one time range, so citations are always exact.
- **RRF instead of mixing raw scores.** Cosine scores from bge and CLIP are on different scales, while ranks can be compared.
- **Postgres is the system of record; Qdrant can be rebuilt.** Reindexing after a model change needs no re-upload.
- **Async ingestion, synchronous query.** Docling and Whisper take minutes, so they run in workers. A query stays at two or three vector searches plus one LLM call.
- **Provider-neutral LLM interface.** GPT-4o, Claude and self-hosted Qwen-VL are interchangeable, so the eval can compare them on identical retrieval.

## 8. Roadmap

- Video keyframes (scene-change sampling) → `ChunkKind.PAGE` drafts, so slides recorded on video are searchable visually.
- Cross-encoder reranker (bge-reranker) on the text hits before the prompt.
- Speaker diarisation (pyannote) to tell the lecturer apart from student questions.
- Structured extraction for the invoice variant: line items → JSON → SQL questions ("total spent on travel in March").
- Alembic migrations, JWT auth, per-tenant quotas, S3 lifecycle rules, OpenTelemetry traces.
