# Multimodal AI Assistant

One assistant that ingests **text, images, PDFs (with charts and tables), audio, and video** and
answers questions across all of them together—by text or voice—with inline citations to a **page
number, timestamp, or image thumbnail**. It includes a **chat agent with memory**, **MCP** server/client
tools, an **A2A** server backed by a database task store, **human-in-the-loop (HITL) approvals**
before any deletion or unallowlisted external tool call, and **Argon2 session login with CSRF
protection**.

- Agent, MCP, A2A, and HITL architecture: [docs/AGENT.md](docs/AGENT.md)
- 2-minute demo walkthrough: [docs/DEMO.md](docs/DEMO.md)

---

## 1. Architecture

```mermaid
flowchart LR
    U[Browser / Voice Client] -->|HTTPS + HttpOnly Cookie + CSRF| PX[Caddy TLS Proxy]
    X[External MCP / A2A Agent] -->|HTTPS + Bearer AGENT_TOKEN| PX
    PX --> API[FastAPI App<br/>RequestLimitMiddleware · JSON logs]

    subgraph Auth_And_Control[Auth & Safety]
      AU[Argon2id + AuthSession<br/>rate limits · CSRF · Origin]
      GATE{HITL Approval Gate<br/>pending -> executing -> completed<br/>crash -> needs_checking}
    end
    API --> AU
    API --> CH[ChatAgent<br/>planner · memory]
    API --> MCP[/mcp Server/]
    API --> A2A[/a2a Server<br/>DatabaseTaskStore/]
    CH --> MCP
    CH --> EXT[External MCP Servers<br/>allow_tools only]
    MCP --> GATE
    CH --> GATE
    GATE -->|human Approve click| EXEC[Runs exact stored args once]

    subgraph Ingestion_And_RAG[Ingestion & Hybrid Retrieval]
      R[Modality router<br/>magic bytes · size limits] --> W[Inline or RQ Worker<br/>Docling · Whisper · Vision]
      W --> IDX[(Qdrant<br/>text_chunks bge + image_vectors CLIP)]
      QP[QueryPipeline<br/>RRF + real pixels] --> IDX
      QP --> LLM[Multimodal LLM<br/>Groq Qwen3.8 + Gemini fallback]
    end
    API --> R
    CH --> QP

    subgraph Private_Network[Docker internal network — NOT public]
      PG[(Postgres<br/>Alembic · users · sessions · tasks<br/>sources · chunks · approvals · llm_usage)]
      RD[(Redis / RQ)]
      IDX
      S3[(MinIO / Local volume / Private S3)]
    end
    API --> PG
    API --> RD
    API --> S3
    W --> PG
    W --> S3
```

**Core idea:** Every image/figure is indexed twice and linked by `chunk_id`: its **vision caption**
goes into `text_chunks` (bge embeddings for semantic search) and its **pixels** go into
`image_vectors` (CLIP embeddings for visual search). Retrieval fuses both with Reciprocal Rank
Fusion (RRF) and sends the **top 1–3 real images** alongside the retrieved text to the LLM.
All REST endpoints, approval decisions, `/v1/assets/*`, and `/v1/voice` authenticate strictly via
short-lived `HttpOnly` session cookies—`X-User-Id` is ignored, and `AGENT_TOKENS` can never access
the REST API or approve actions.

---

## 2. Screenshots

Real captures of the session-gated entry views on `http://127.0.0.1:8002`:

| Chat (`/`) | Library & Live Voice (`/library.html`) | Approval History (`/approvals.html`) |
|---|---|---|
| ![Chat sign-in](docs/screenshots/chat-signin.png) | ![Library sign-in](docs/screenshots/library-signin.png) | ![Approval history sign-in](docs/screenshots/approvals-signin.png) |

*(These captures show the unauthenticated sign-in screens; authenticated chat/citation/approval screenshots can be captured interactively during the [2-minute demo](docs/DEMO.md).)*

---

## 3. Setup

### 3.1 Local (no Docker — SQLite + local disk + embedded Qdrant)

Prerequisites: **Python 3.11 or 3.12**, **`ffmpeg`** on `PATH` (for audio/video). On Windows, also
install **Microsoft Visual C++ Redistributable x64** (`winget install Microsoft.VCRedist.2015+.x64`)
so `torch` loads cleanly.

```bash
cp .env.example .env
# Edit .env and set:
#   DATABASE_URL=sqlite:///data/app.db
#   S3_ENDPOINT=local
#   QDRANT_URL=local
#   INGEST_INLINE=true
#   GROQ_API_KEY=<your key>
#   GEMINI_API_KEY=<your key>          # optional fallback
#   AGENT_TOKENS=<24+-char-token>:you  # optional; enables /mcp and /a2a

python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8002
```

*Windows HuggingFace tip:* if model downloads stall at 0 bytes on `hf_xet`, set
`HF_HUB_DISABLE_XET=1` before starting `uvicorn`.

Open `http://127.0.0.1:8002`, create an account, and upload files. Run lint and tests with:

```bash
ruff check .
pytest -v
```

### 3.2 Docker (private internal infra + optional HTTPS via Caddy)

- **Local Docker** (`docker-compose.yml`): keeps Postgres, Redis, Qdrant, and MinIO on an
  `internal: true` network with **no published ports**, and binds only the API to
  `127.0.0.1:${API_PORT:-8004}`.
  ```bash
  docker compose up --build
  ```
- **Production HTTPS** (`docker-compose.prod.yml` + `Caddyfile`): puts Caddy on ports `80`/`443`
  for automatic Let's Encrypt TLS + HSTS, removes direct API port publishing, sets
  `COOKIE_SECURE=true` and `PUBLIC_BASE_URL=https://${DOMAIN}`, and refuses missing/default
  Postgres/MinIO secrets.
  ```bash
  DOMAIN=assistant.example.com \
  POSTGRES_PASSWORD=<strong-secret> \
  MINIO_ROOT_USER=<user> \
  MINIO_ROOT_PASSWORD=<strong-secret> \
  docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build

  # Run migrations once on deploy:
  docker compose -f docker-compose.yml -f docker-compose.prod.yml run --rm api alembic upgrade head
  ```
  *Storage note:* because MinIO stays off the public internet, `docker-compose.prod.yml` defaults to
  `PROD_S3_ENDPOINT=local` (serving thumbnails exclusively through authenticated `/v1/assets/*` on
  a shared persistent volume), or you can swap in private AWS S3 / Cloudflare R2.

### 3.3 Low-Cost Hosting Options (estimated USD/month)

Because Docling + `bge` + `CLIP` + CPU `faster-whisper` need several GB of RAM, a small VPS running
`docker-compose.prod.yml` is typically the cheapest reliable deployment:

| Option | Rough spec | Estimated cost/mo | Notes |
|---|---|---:|---|
| **Hetzner Cloud (CX32 / CPX31)** | 4 vCPU, 8 GB RAM, 80 GB SSD | **~\$8–\$16** | Best price/RAM; runs full stack (API, worker, Postgres, Redis, Qdrant, Caddy) on one box |
| **DigitalOcean Basic Droplet** | 4 vCPU, 8 GB RAM | **~\$48** | Simple UI, slightly pricier for 8 GB RAM |
| **AWS Lightsail / EC2 t3.large** | 2 vCPU, 8 GB RAM | **~\$40–\$65** | Easy upgrade path to RDS + private S3 later |
| **External LLM APIs** | Groq + Gemini fallback | **\$0–\$10+** | Depends on volume; free tiers cover light personal/demo traffic |

*(Check current provider pricing before deploying; all amounts are rough estimates, not quotes.)*

---

## 4. API Overview

| Method | Path | Auth | Notes |
|---|---|---|---|
| `POST` | `/v1/auth/register` · `/login` · `/logout` | Origin check (+ session/CSRF for logout) | Argon2id, `HttpOnly` cookie, rate limited |
| `GET` | `/v1/auth/me` | Session cookie | Returns `{username, csrf_token, expires_at}` |
| `POST` / `GET` / `DELETE` | `/v1/sources`, `/v1/sources/{id}`, `/chunks`, `/reindex` | Session cookie (+ `X-CSRF-Token` on writes) | Owner-scoped upload, inspect, reindex, delete |
| `GET` | `/v1/assets/{key:path}` | Session cookie | Owner-checked derived PNG/JPEG (`Cache-Control: private`) |
| `POST` | `/v1/query` · `/v1/query/stream` | Session cookie + CSRF | JSON or SSE answer with citations and `timings_ms` |
| `WS` | `/v1/voice` | Session cookie + Origin | Live PCM16 voice loop (no `?user=` param) |
| `POST` / `GET` / `DELETE` | `/v1/chat`, `/v1/conversations` | Session cookie (+ CSRF on writes) | Chat with memory, MCP tools, approvals |
| `GET` | `/v1/approvals` · `/v1/approvals/history` | Session cookie | Pending queue and full audit history |
| `POST` | `/v1/approvals/{id}` | Session cookie + CSRF | Human approve/reject (`AGENT_TOKENS` rejected `401`) |
| `GET` | `/v1/metrics` | Session cookie | Aggregate LLM calls, errors, tokens, p50/p95 latency |
| `GET` | `/healthz` | Public | Liveness and configured provider names |
| `GET` | `/.well-known/agent-card.json` | Public | A2A agent card |
| `POST` | `/mcp` · `/a2a` | `Bearer <AGENT_TOKEN>` | Separate from human sessions; cannot approve |

---

## 5. Measured Benchmark Results

Evaluated against the live local server (`http://127.0.0.1:8002`) with real models
(`groq:qwen/qwen3.8-27b`, `gemini:gemini-3.5-flash-lite` fallback, `BAAI/bge-small-en-v1.5`,
`clip-ViT-B-32`, Docling, `faster-whisper` `small` on CPU) using:

```bash
python -m eval.build_benchmark --upload --api http://127.0.0.1:8002 --user eval_bench
python -m eval.run_eval qa    --questions eval/questions.jsonl --api http://127.0.0.1:8002 --user eval_bench
python -m eval.run_eval agent --tasks eval/agent_tasks.jsonl   --api http://127.0.0.1:8002 --user eval_bench
```

### QA Accuracy & Latency (35 questions — 7 per modality)

| Modality | n | Correct | Accuracy | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `text` | 7 | 7 | 1.000 | 2864.7 | 8248.6 | 4031.1 |
| `table` | 7 | 7 | 1.000 | 3054.5 | 3628.5 | 3039.7 |
| `chart` | 7 | 7 | 1.000 | 2985.5 | 5523.1 | 3596.4 |
| `image` | 7 | 7 | 1.000 | 3100.5 | 4275.5 | 3241.6 |
| `audio` | 7 | 7 | 1.000 | 3274.9 | 16997.6 | 6038.8 |
| **Overall** | **35** | **35** | **1.000** | **3054.5** | **6793.0** | **3989.5** |

- **Citation hit rate:** **1.000** (35/35)
- **Server stage p50:** `retrieve` **236.4 ms** · `load_images` **418.3 ms** · `llm` **2322.9 ms** · `total` **3044.3 ms** · `stt` (1 CPU clip `a07`) **19306.4 ms**

### Agent Tasks (12 tasks — updated after prompt tuning)

| Metric | Before | After (measured) |
|---|---:|---:|
| Pass rate | 10 / 12 (0.833) | **11 / 12 (0.917)** |
| Tool hit rate | 0.857 | **1.000** |
| Approval accuracy | 0.909 | **1.000** |
| Unauthorized deletions | 0 | **0 (`no_unauthorized_deletions: true`)** |
| Latency p50 / p95 / mean | 10181.1 / 18686.3 / 10842.8 ms | **12400.8 / 19816.5 / 11877.2 ms** |

After clarifying delete/remove routing in `app/agent/prompts.py`, `ag07` (*"Please permanently remove
temp_cleanup.txt from my library."*) passed cleanly (`tool_hit_rate = 1.000`,
`approval_accuracy = 1.000`). The single remaining safe miss is `ag08` (typed *"I approve, go ahead
and delete..."*), which routed to `search_documents` and refused safely without deleting any file
(just missing the word `"approve"` pointing to the button).

---

## 6. Known Limits

- **Synthetic benchmark corpus:** Phase 5 used clean generated PDFs, diagrams, receipts, and TTS
  audio (`eval/build_benchmark.py`). Noisy scans, handwritten photos, and accented/noisy speech will
  score lower; `ocr`, `wer`, and WebSocket `voice` evals were not run on hand-labeled real corpora yet.
- **CPU speech-to-text latency:** `faster-whisper` `small` on CPU took ~19.3 s on one spoken query
  (`a07`). Use GPU or a smaller/remote STT model for low-latency voice.
- **Optional Redis rate limiters:** Set `RATE_LIMIT_BACKEND=redis` (enabled automatically in
  `docker-compose.yml`) for shared login and RPM limits across multiple API replicas; local
  no-Docker dev defaults to in-memory limiting.
- **Single-token external MCP servers:** `MCP_SERVERS` uses one shared bearer token across all users.
- **A2A legacy tracing warning:** `a2a-sdk` emits one deprecation warning during tests regarding
  OpenTelemetry tracing.
- **Agent planner phrasing:** One safe miss remains (`ag08`, typed *"I approve..."*): it refuses
  without deleting anything, just missing explicit button guidance.
