import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings, get_settings
from app.core.images import prepare_for_llm
from app.index.qdrant_store import VectorStore, get_vector_store
from app.llm.base import LLM, ImagePart, TextPart
from app.llm.providers import FallbackLLM, GeminiChat, OpenAIChat
from app.storage.db import _sessionmaker
from app.storage.object_store import get_object_store


class _BoomLLM(LLM):
    def __init__(self, stream_before_error: list[str] | None = None):
        self.stream_before_error = stream_before_error or []

    def complete(self, system, parts, max_tokens=1024, temperature=0.2) -> str:
        raise RuntimeError("primary failed")

    def stream(self, system, parts, max_tokens=1024, temperature=0.2):
        yield from self.stream_before_error
        raise RuntimeError("stream failed")


class _OkLLM(LLM):
    def complete(self, system, parts, max_tokens=1024, temperature=0.2) -> str:
        return "fallback ok"

    def stream(self, system, parts, max_tokens=1024, temperature=0.2):
        yield from ["fallback ", "stream"]


def test_fallback_llm_complete_and_stream():
    fb = FallbackLLM(_BoomLLM(), _OkLLM())
    assert fb.complete("sys", [TextPart("hi")]) == "fallback ok"
    assert "".join(fb.stream("sys", [TextPart("hi")])) == "fallback stream"


def test_fallback_llm_does_not_swallow_mid_stream_failure():
    fb = FallbackLLM(_BoomLLM(stream_before_error=["partial "]), _OkLLM())
    it = fb.stream("sys", [TextPart("hi")])
    assert next(it) == "partial "
    with pytest.raises(RuntimeError, match="stream failed"):
        next(it)


def test_message_part_formatting():
    parts = [TextPart("hello"), ImagePart(b"pngbytes", "image/png")]
    gem = GeminiChat._input(parts)
    assert gem[0] == {"type": "text", "text": "hello"}
    assert gem[1]["type"] == "image" and gem[1]["mime_type"] == "image/png"

    oai = OpenAIChat._content(parts)
    assert oai[0] == {"type": "text", "text": "hello"}
    assert oai[1]["type"] == "image_url"
    assert oai[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_prepare_for_llm_upscales_tiny_images():
    buf = io.BytesIO()
    Image.new("RGB", (4, 8), "red").save(buf, "PNG")
    out, mime = prepare_for_llm(buf.getvalue())
    assert mime == "image/png"
    img = Image.open(io.BytesIO(out))
    assert min(img.size) >= 32


def test_resolved_gemini_key():
    s = Settings(gemini_api_key="", google_api_key="g-key")
    assert s.resolved_gemini_key == "g-key"


def test_qdrant_memory_handles_missing_collections(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    get_settings.cache_clear()
    try:
        vs = VectorStore()
        assert vs.search(vs.text_col, [0.0] * 4, "u", 5) == []
        vs.delete_source("nonexistent-id")  # must not raise 404

        vs.ensure_collections(4, 4)
        cid = "11111111-1111-1111-1111-111111111111"
        vs.upsert(vs.text_col, [cid], [[1.0, 0.0, 0.0, 0.0]], [{
            "owner": "u", "source_id": "s1", "kind": "text", "filename": "a.txt", "text": "alpha"
        }])
        hits = vs.search(vs.text_col, [1.0, 0.0, 0.0, 0.0], "u", 5)
        assert len(hits) == 1 and hits[0].text == "alpha"
        vs.delete_source("s1")
        assert vs.search(vs.text_col, [1.0, 0.0, 0.0, 0.0], "u", 5) == []
    finally:
        get_settings.cache_clear()


def test_local_object_store_and_api_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("S3_ENDPOINT", "local")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv("INGEST_INLINE", "true")

    for fn in (get_settings, _sessionmaker, get_object_store, get_vector_store):
        fn.cache_clear()

    from app.api.deps import get_router
    from app.api.routes_query import get_pipeline
    get_router.cache_clear()
    get_pipeline.cache_clear()

    seen: list[str] = []
    monkeypatch.setattr("app.workers.tasks.ingest_source", lambda sid: seen.append(sid))

    try:
        store = get_object_store()
        store.ensure_bucket()
        store.put_bytes("derived/s1/c1.png", b"imgdata", "image/png")
        assert store.get_bytes("derived/s1/c1.png") == b"imgdata"
        assert store.presigned_url("derived/s1/c1.png") == "/v1/assets/derived/s1/c1.png"

        from app.main import app
        with TestClient(app) as client:
            h = client.get("/healthz")
            assert h.status_code == 200 and h.json()["ok"] is True

            r = client.post("/v1/sources", headers={"X-User-Id": "alice"},
                            files={"file": ("notes.txt", b"Hello multimodal world", "text/plain")})
            assert r.status_code == 202
            sid = r.json()["source_id"]
            assert seen == [sid]

            r2 = client.post(f"/v1/sources/{sid}/reindex", headers={"X-User-Id": "alice"})
            assert r2.status_code == 202
            assert seen == [sid, sid]

            lst = client.get("/v1/sources", headers={"X-User-Id": "alice"}).json()
            assert len(lst) == 1 and lst[0]["filename"] == "notes.txt"

            chunks = client.get(f"/v1/sources/{sid}/chunks", headers={"X-User-Id": "alice"})
            assert chunks.status_code == 200 and chunks.json() == []

            assert client.get("/v1/assets/derived/s1/c1.png").status_code == 200
            assert client.get("/v1/assets/raw/alice/secret.txt").status_code == 404

            del_r = client.delete(f"/v1/sources/{sid}", headers={"X-User-Id": "alice"})
            assert del_r.status_code == 204
            assert client.get("/v1/sources", headers={"X-User-Id": "alice"}).json() == []
    finally:
        for fn in (get_settings, _sessionmaker, get_object_store, get_vector_store, get_router, get_pipeline):
            fn.cache_clear()
