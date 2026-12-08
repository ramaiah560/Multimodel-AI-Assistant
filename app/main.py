"""FastAPI app.  uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api import routes_query, routes_sources
from app.config import get_settings
from app.storage.db import init_db
from app.storage.object_store import get_object_store


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    get_object_store().ensure_bucket()
    yield


app = FastAPI(title="Multimodal Assistant", version="0.1.0", lifespan=lifespan)
app.include_router(routes_sources.router)
app.include_router(routes_sources.assets_router)
app.include_router(routes_query.router)


@app.get("/healthz")
def healthz():
    s = get_settings()
    return {
        "ok": True,
        "llm": f"{s.llm_provider}:{s.llm_model}",
        "vision": f"{s.vision_provider}:{s.vision_model}",
        "fallback": f"{s.fallback_llm_provider}:{s.fallback_llm_model}" if s.fallback_llm_provider else None,
        "tts": s.tts_provider,
        "ingest_inline": s.ingest_inline,
    }


web = Path(__file__).resolve().parent.parent / "web"
if web.exists():
    app.mount("/", StaticFiles(directory=web, html=True), name="web")
