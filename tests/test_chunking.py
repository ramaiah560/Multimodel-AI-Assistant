from app.core.schemas import ChunkKind
from app.ingestion.chunking import chunk_segments, split_text
from app.speech.stt import Segment


def test_short_text_single_chunk():
    assert split_text("Hello world.") == ["Hello world."]
    assert split_text("   ") == []


def test_long_text_respects_limit_and_overlaps():
    sentences = [f"Sentence number {i} talks about topic {i % 7}." for i in range(200)]
    chunks = split_text(" ".join(sentences), max_chars=400, overlap=80)
    assert len(chunks) > 5
    assert all(len(c) <= 400 + 80 for c in chunks)
    # consecutive chunks share some words (overlap)
    assert set(chunks[0].split()[-5:]) & set(chunks[1].split()[:20])


def test_giant_unit_is_hard_split():
    chunks = split_text("x" * 5000, max_chars=1000, overlap=0)
    assert len(chunks) == 5 and all(len(c) <= 1000 for c in chunks)


def _segs(n, dur=7.0, punct_every=3):
    return [Segment(i * dur, (i + 1) * dur, f"part {i}" + ("." if i % punct_every == punct_every - 1 else ""))
            for i in range(n)]


def test_transcript_windows_between_30_and_60s():
    drafts = chunk_segments(_segs(40), min_s=30, max_s=60)
    assert all(d.kind == ChunkKind.TRANSCRIPT for d in drafts)
    for d in drafts[:-1]:
        assert 30 <= d.t_end - d.t_start <= 60
    # contiguous coverage, nothing lost
    assert drafts[0].t_start == 0 and drafts[-1].t_end == 40 * 7.0
    assert sum(len(d.text.split()) for d in drafts) == 80


def test_transcript_breaks_at_max_without_punctuation():
    drafts = chunk_segments(_segs(30, dur=10, punct_every=999), min_s=30, max_s=60)
    assert all(d.t_end - d.t_start <= 60 for d in drafts)
