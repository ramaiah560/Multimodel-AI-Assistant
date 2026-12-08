"""Worker entrypoints. Run with:  rq worker ingest --url $REDIS_URL
Models load once per worker process (lru_cache), so keep workers long-lived."""
import logging

from app.ingestion.pipeline import IngestionPipeline

logging.basicConfig(level=logging.INFO)


def ingest_source(source_id: str) -> None:
    IngestionPipeline().run(source_id)
