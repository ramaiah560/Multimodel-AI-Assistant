import asyncio

import numpy as np
import pytest

from app.voice.streaming import Endpointer, SentenceBuffer, iterate_in_thread


def test_sentence_buffer_releases_whole_sentences():
    sb = SentenceBuffer(min_chars=20)
    out = []
    for tok in ["The", "total", "on", "the", "receipt", "is", "$42.50.", "It", "was", "paid", "by", "card", "on", "3", "March.", "Thanks"]:
        out += sb.push(tok + " ")
    out += sb.flush()
    assert out == ["The total on the receipt is $42.50.", "It was paid by card on 3 March.", "Thanks"]


def test_sentence_buffer_merges_short_sentences():
    sb = SentenceBuffer(min_chars=40)
    assert sb.push("Yes. ") == []
    assert sb.push("The chart peaks in March at 120 units. ") == ["Yes. The chart peaks in March at 120 units."]


def _tone(ms, amp):
    n = int(16000 * ms / 1000)
    return (np.sin(np.arange(n) * 0.1) * amp).astype(np.int16).tobytes()


def test_endpointer_detects_one_utterance():
    ep = Endpointer(silence_ms=300)
    assert ep.feed(_tone(200, 0)) is None          # leading silence
    assert ep.feed(_tone(800, 8000)) is None       # speech
    utt = ep.feed(_tone(400, 0))                   # trailing silence ends it
    assert utt is not None
    assert len(utt) >= len(_tone(800, 8000))


def test_endpointer_ignores_blips_and_flush():
    ep = Endpointer(silence_ms=300, min_speech_ms=250)
    assert ep.feed(_tone(60, 8000) + _tone(400, 0)) is None   # 60 ms click, not speech
    ep.feed(_tone(500, 8000))
    assert ep.flush() is not None                              # push-to-talk release


def test_iterate_in_thread_preserves_order_and_errors():
    async def collect(it):
        return [x async for x in iterate_in_thread(it)]

    assert asyncio.run(collect(iter(range(100)))) == list(range(100))

    def boom():
        yield 1
        raise RuntimeError("tts failed")

    with pytest.raises(RuntimeError, match="tts failed"):
        asyncio.run(collect(boom()))
