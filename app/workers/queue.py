"""Job queue (Redis + RQ). Ingestion is slow (Docling, Whisper, captions), so it never
runs on the request path."""
from functools import lru_cache

from redis import Redis
from rq import Queue, Retry

from app.config import get_settings


@lru_cache
def get_queue() -> Queue:
    return Queue("ingest", connection=Redis.from_url(get_settings().redis_url))


def enqueue_ingest(source_id: str) -> None:
    get_queue().enqueue("app.workers.tasks.ingest_source", source_id,
                        job_id=f"ingest-{source_id}", job_timeout=3 * 3600,
                        retry=Retry(max=2, interval=[30, 120]))
