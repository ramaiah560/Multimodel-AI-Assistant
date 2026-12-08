"""Central configuration. Every value can be overridden by an env var of the same name."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- infrastructure -------------------------------------------------
    database_url: str = "postgresql+psycopg://mm:mm@localhost:5432/mm"
    redis_url: str = "redis://localhost:6379/0"
    ingest_inline: bool = False  # True = run ingestion in-process (dev), False = RQ worker

    s3_endpoint: str | None = "http://localhost:9000"  # None => real AWS S3; "local" => local filesystem
    s3_public_endpoint: str | None = None
    s3_bucket: str = "mm-raw"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_region: str = "us-east-1"
    presign_ttl_s: int = 3600
    storage_dir: str = "data/storage"

    qdrant_url: str = "http://localhost:6333"            # "local" => embedded disk; ":memory:" => in-memory
    qdrant_path: str = "data/qdrant"
    qdrant_api_key: str | None = None
    text_collection: str = "text_chunks"
    image_collection: str = "image_vectors"

    # --- router / safety ------------------------------------------------
    max_upload_mb: int = 200
    max_pdf_pages: int = 300
    max_image_pixels: int = 60_000_000
    max_audio_minutes: int = 180

    # --- models -----------------------------------------------------------
    text_embed_model: str = "BAAI/bge-small-en-v1.5"      # 384-d
    text_query_prefix: str = "Represent this sentence for searching relevant passages: "
    clip_model: str = "clip-ViT-B-32"                     # 512-d, text+image in one space
    embed_device: str = "cpu"

    whisper_model: str = "small"            # ingest quality
    whisper_realtime_model: str = "base.en" # voice loop latency
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"

    # LLM: "groq" | "gemini" | "openai" | "openai_compatible" | "anthropic"
    llm_provider: str = "groq"
    llm_model: str = "qwen/qwen3.8-27b"
    vision_provider: str = "groq"
    vision_model: str = "qwen/qwen3.8-27b"
    fallback_llm_provider: str | None = "gemini"
    fallback_llm_model: str | None = "gemini-3.5-flash-lite"
    fallback_vision_provider: str | None = "gemini"
    fallback_vision_model: str | None = "gemini-3.5-flash-lite"

    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_api_key: str | None = None
    google_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    anthropic_api_key: str | None = None

    # TTS: "edge" | "local" | "piper" | "gemini" | "openai" | "elevenlabs"
    tts_provider: str = "edge"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "alloy"
    tts_sample_rate: int = 24000
    edge_tts_voice: str = "en-US-AriaNeural"
    piper_binary: str = "piper"
    piper_model_path: str | None = None
    piper_sample_rate: int = 22050
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str | None = None
    elevenlabs_model: str = "eleven_flash_v2_5"

    @property
    def resolved_gemini_key(self) -> str | None:
        val = (self.gemini_api_key or self.google_api_key or "").strip()
        return val or None

    # --- chunking / retrieval ---------------------------------------------
    text_chunk_chars: int = 1200
    text_chunk_overlap: int = 150
    audio_chunk_min_s: float = 30.0
    audio_chunk_max_s: float = 60.0
    pdf_index_page_images: bool = True  # slides: embed whole page as an image too
    caption_concurrency: int = 4

    top_k_text: int = 8
    top_k_images: int = 3          # actual images sent to the LLM (1-3)
    retrieval_candidates: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
