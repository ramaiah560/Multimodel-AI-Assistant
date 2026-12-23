from app.core.hits import Hit
from app.query.citations import extract_citations, format_ts, strip_markers
from app.retrieval.fusion import rrf


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["c", "a", "d"]])
    assert [x for x, _ in fused][:2] == ["a", "c"]


def test_rrf_weights():
    fused = rrf([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"


def _hit(**kw):
    base = {"chunk_id": "c", "source_id": "s", "filename": "lecture.pdf", "kind": "text", "text": "t", "score": 1.0}
    return Hit(**(base | kw))


def test_format_ts():
    assert format_ts(None) is None
    assert format_ts(75.4) == "1:15"
    assert format_ts(3725) == "1:02:05"


def test_extract_citations_maps_pages_timestamps_thumbnails():
    text_refs = [_hit(page=4), _hit(filename="rec.mp4", kind="transcript", t_start=754.0, t_end=800.0)]
    image_refs = [_hit(kind="figure", page=12, object_key="derived/s/x.png")]
    answer = "Loss plateaus at epoch 15 [I1]. The lecturer says so at 12:34 [S2, S1]. Bogus [S9]."
    cits = extract_citations(answer, text_refs, image_refs, url_for=lambda k: f"https://cdn/{k}")
    assert [c.label for c in cits] == ["I1", "S2", "S1"]  # order of appearance, bogus dropped
    assert cits[0].thumbnail_url == "https://cdn/derived/s/x.png.thumb.jpg"
    assert cits[1].timestamp == "12:34"
    assert cits[2].page == 4


def test_strip_markers_for_tts():
    assert strip_markers("Total is $42 [S1, I2]. Paid by card [S3].") == "Total is $42. Paid by card."
