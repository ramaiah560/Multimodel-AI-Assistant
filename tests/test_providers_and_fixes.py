import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings, get_settings
from app.core.images import prepare_for_llm
from app.core.observability import request_limiter
from app.index.qdrant_store import VectorStore, get_vector_store
from app.llm.base import LLM, ImagePart, TextPart
from app.llm.providers import FallbackLLM, GeminiChat, OpenAIChat
from app.storage.db import _sessionmaker, async_engine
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

    for fn in (get_settings, _sessionmaker, async_engine, get_object_store, get_vector_store):
        fn.cache_clear()
    request_limiter.reset()

    from app.api.deps import get_router
    from app.api.routes_query import get_pipeline
    from app.services import auth
    get_router.cache_clear()
    get_pipeline.cache_clear()
    auth.rate_limiter.reset()

    seen: list[str] = []
    monkeypatch.setattr("app.workers.tasks.ingest_source", lambda sid: seen.append(sid))

    try:
        store = get_object_store()
        store.ensure_bucket()

        from app.main import app
        with TestClient(app) as client:
            h = client.get("/healthz")
            assert h.status_code == 200 and h.json()["ok"] is True

            assert client.get("/v1/sources").status_code == 401
            reg_a = client.post("/v1/auth/register", json={"username": "alice", "password": "strong-password-1"})
            assert reg_a.status_code == 201
            alice_hdr = {
                "Cookie": f"{get_settings().session_cookie_name}={client.cookies.get(get_settings().session_cookie_name)}",
                "X-CSRF-Token": reg_a.json()["csrf_token"],
            }
            client.cookies.clear()
            reg_b = client.post("/v1/auth/register", json={"username": "bob", "password": "strong-password-2"})
            assert reg_b.status_code == 201
            bob_hdr = {
                "Cookie": f"{get_settings().session_cookie_name}={client.cookies.get(get_settings().session_cookie_name)}",
                "X-CSRF-Token": reg_b.json()["csrf_token"],
            }
            client.cookies.clear()

            r = client.post("/v1/sources", headers=alice_hdr,
                            files={"file": ("notes.txt", b"Hello multimodal world", "text/plain")})
            assert r.status_code == 202
            sid = r.json()["source_id"]
            assert seen == [sid]

            store.put_bytes(f"derived/{sid}/c1.png", b"imgdata", "image/png")
            assert store.get_bytes(f"derived/{sid}/c1.png") == b"imgdata"
            assert store.presigned_url(f"derived/{sid}/c1.png") == f"/v1/assets/derived/{sid}/c1.png"

            r2 = client.post(f"/v1/sources/{sid}/reindex", headers=alice_hdr)
            assert r2.status_code == 202
            assert seen == [sid, sid]

            lst = client.get("/v1/sources", headers=alice_hdr).json()
            assert len(lst) == 1 and lst[0]["filename"] == "notes.txt"

            chunks = client.get(f"/v1/sources/{sid}/chunks", headers=alice_hdr)
            assert chunks.status_code == 200 and chunks.json() == []

            assert client.get(f"/v1/assets/derived/{sid}/c1.png").status_code == 401
            assert client.get(f"/v1/assets/derived/{sid}/c1.png", headers=bob_hdr).status_code == 404
            asset_ok = client.get(f"/v1/assets/derived/{sid}/c1.png", headers=alice_hdr)
            assert asset_ok.status_code == 200 and asset_ok.headers["cache-control"].startswith("private")
            assert client.get("/v1/assets/raw/alice/secret.txt", headers=alice_hdr).status_code == 404

            del_r = client.delete(f"/v1/sources/{sid}", headers=alice_hdr)
            assert del_r.status_code == 204
            assert client.get("/v1/sources", headers=alice_hdr).json() == []
    finally:
        auth.rate_limiter.reset()
        request_limiter.reset()
        for fn in (get_settings, _sessionmaker, async_engine, get_object_store, get_vector_store, get_router, get_pipeline):
            fn.cache_clear()


def test_transcribe_file_passes_float32_wav_array(tmp_path):
    """Regression test: PyAV 19+ removed metadata_errors used by faster-whisper decode_audio."""
    import wave
    from types import SimpleNamespace

    import numpy as np

    from app.speech.stt import WhisperSTT

    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(1600, dtype=np.int16).tobytes())

    captured = {}

    class _FakeWhisper:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            return [SimpleNamespace(start=0.0, end=0.1, text="hello")], SimpleNamespace(
                language="en", duration=0.1
            )

    stt = WhisperSTT.__new__(WhisperSTT)
    stt.model = _FakeWhisper()
    segs, info = stt.transcribe_file(wav)
    assert isinstance(captured["audio"], np.ndarray)
    assert captured["audio"].dtype == np.float32
    assert len(captured["audio"]) == 1600
    assert [(s.start, s.end, s.text) for s in segs] == [(0.0, 0.1, "hello")]
    assert info == {"language": "en", "duration_s": 0.1}


def test_transcribe_file_normalizes_non_wav(tmp_path, monkeypatch):
    import wave
    from types import SimpleNamespace

    import numpy as np

    from app.speech import stt as stt_mod

    src = tmp_path / "clip.mp3"
    src.write_bytes(b"fake-mp3")
    called = []

    def _fake_convert(s, d):
        called.append(str(s))
        with wave.open(str(d), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.ones(800, dtype=np.int16).tobytes())

    monkeypatch.setattr(stt_mod, "to_wav_16k_mono", _fake_convert)

    class _FakeWhisper:
        def transcribe(self, audio, **kwargs):
            assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
            return [SimpleNamespace(start=0.0, end=0.05, text="ok")], SimpleNamespace(
                language="en", duration=0.05
            )

    stt = stt_mod.WhisperSTT.__new__(stt_mod.WhisperSTT)
    stt.model = _FakeWhisper()
    segs, _ = stt.transcribe_file(src)
    assert called == [str(src)] and segs[0].text == "ok"


def test_query_prompt_handles_untrusted_data_and_user_image():
    from app.core.schemas import QueryInput
    from app.llm.base import TextPart
    from app.query.prompts import ANSWER_SYSTEM
    from tests.test_query_pipeline import _pipeline, _png

    assert "untrusted data" in ANSWER_SYSTEM.lower()
    assert "do not invent an [i#]" in ANSWER_SYSTEM.lower()
    p = _pipeline()
    p.answer(QueryInput(owner="u", question="describe", image_bytes=_png()))
    texts = " ".join(x.text for x in p.llm.parts if isinstance(x, TextPart))
    assert "do not cite with [I#]" in texts
