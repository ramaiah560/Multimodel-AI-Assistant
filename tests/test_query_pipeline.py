"""Query pipeline with fake retriever / object store / LLM: checks prompt assembly
(text sources + real images + user image), citations and streaming events."""
import io

from PIL import Image

from app.core.hits import Hit
from app.core.schemas import QueryInput
from app.llm.base import ImagePart, TextPart
from app.query.pipeline import QueryPipeline
from app.retrieval.retriever import RetrievalResult


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, "PNG")
    return buf.getvalue()


class FakeRetriever:
    def retrieve(self, question, owner, query_image=None, source_ids=None):
        return RetrievalResult(
            text_hits=[Hit("c1", "s1", "lecture3.pdf", "table", "| Model | Top-1 |\n| ResNet-50 | 76.1% |", 1, page=12),
                       Hit("c2", "s2", "rec.mp4", "transcript", "the exam focuses on regularisation", 1,
                           t_start=754, t_end=800)],
            image_hits=[Hit("c3", "s1", "lecture3.pdf", "figure", "learning curve", 1, page=14,
                            object_key="derived/s1/c3.png")])


class FakeStore:
    def get_bytes(self, key):
        return _png()

    def presigned_url(self, key):
        return f"https://minio/{key}"


class FakeLLM:
    def __init__(self):
        self.parts = None

    def complete(self, system, parts, **kw):
        self.parts = parts
        return "ResNet-50 gets 76.1% [S1]; loss flattens near epoch 15 [I1]."

    def stream(self, system, parts, **kw):
        self.parts = parts
        yield from ["ResNet-50 gets ", "76.1% [S1]."]


def _pipeline():
    p = QueryPipeline.__new__(QueryPipeline)
    p.retriever, p.store, p.llm, p.voice_mode = FakeRetriever(), FakeStore(), FakeLLM(), False
    return p


def test_answer_builds_multimodal_prompt_and_citations():
    p = _pipeline()
    resp = p.answer(QueryInput(owner="u", question="Top-1 of ResNet-50?", image_bytes=_png()))
    images = [x for x in p.llm.parts if isinstance(x, ImagePart)]
    texts = " ".join(x.text for x in p.llm.parts if isinstance(x, TextPart))
    assert len(images) == 2                                 # retrieved figure + user image
    assert "[S1] (table, lecture3.pdf p.12)" in texts
    assert "[S2] (transcript, rec.mp4 @ 12:34-13:20)" in texts
    assert "[I1] figure from lecture3.pdf p.14" in texts
    assert texts.rstrip().endswith("QUESTION: Top-1 of ResNet-50?")
    assert [c.label for c in resp.citations] == ["S1", "I1"]
    assert resp.citations[1].thumbnail_url == "https://minio/derived/s1/c3.png.thumb.jpg"
    assert {"retrieve", "load_images", "llm", "total"} <= resp.timings_ms.keys()


def test_stream_events():
    events = list(_pipeline().stream(QueryInput(owner="u", question="q")))
    assert [e["type"] for e in events] == ["question", "token", "token", "citations", "done"]
    assert events[3]["citations"][0]["page"] == 12
    assert "first_token" in events[-1]["timings_ms"]
