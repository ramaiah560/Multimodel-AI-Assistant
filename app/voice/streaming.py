"""Pure building blocks for the voice loop (unit-tested, no model deps)."""
from __future__ import annotations

import asyncio
import collections
import re
from collections.abc import AsyncIterator, Iterable
from typing import TypeVar

import numpy as np

T = TypeVar("T")

_BOUNDARY = re.compile(r"[.!?](?=\s)|\n+")


class SentenceBuffer:
    """Accumulate LLM tokens; release whole sentences so TTS can start on sentence 1
    while the LLM is still writing sentence 2."""

    def __init__(self, min_chars: int = 40) -> None:
        self.min_chars = min_chars
        self.buf = ""

    def push(self, token: str) -> list[str]:
        self.buf += token
        out: list[str] = []
        pos = 0
        while (m := _BOUNDARY.search(self.buf, pos)) is not None:
            cut = m.end()
            if cut < self.min_chars:  # too short to be worth a TTS request; keep growing
                pos = cut
                continue
            sentence = self.buf[:cut].strip()
            if sentence:
                out.append(sentence)
            self.buf, pos = self.buf[cut:], 0
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


class Endpointer:
    """Energy-based end-of-utterance detection on 16 kHz PCM16.
    Swap for Silero VAD in production; the interface stays the same."""

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30, threshold_rms: float = 500.0,
                 silence_ms: int = 600, min_speech_ms: int = 250, preroll_ms: int = 300,
                 max_utterance_s: float = 30.0) -> None:
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2
        self.frame_ms = frame_ms
        self.threshold = threshold_rms
        self.silence_ms, self.min_speech_ms = silence_ms, min_speech_ms
        self.max_frames = int(max_utterance_s * 1000 / frame_ms)
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=max(1, preroll_ms // frame_ms))
        self._pending = b""
        self._reset()

    def _reset(self) -> None:
        self.frames: list[bytes] = []
        self.in_speech = False
        self.speech_ms = 0
        self.trailing_silence_ms = 0

    @staticmethod
    def rms(frame: bytes) -> float:
        a = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(a * a))) if a.size else 0.0

    def feed(self, pcm: bytes) -> bytes | None:
        """Feed audio; returns a finished utterance (bytes) or None."""
        self._pending += pcm
        result = None
        while len(self._pending) >= self.frame_bytes:
            frame, self._pending = self._pending[:self.frame_bytes], self._pending[self.frame_bytes:]
            voiced = self.rms(frame) >= self.threshold
            if not self.in_speech:
                if voiced:
                    self.in_speech = True
                    self.frames = list(self.preroll) + [frame]
                    self.speech_ms = self.frame_ms
                else:
                    self.preroll.append(frame)
                continue
            self.frames.append(frame)
            if voiced:
                self.speech_ms += self.frame_ms
                self.trailing_silence_ms = 0
            else:
                self.trailing_silence_ms += self.frame_ms
            if self.trailing_silence_ms >= self.silence_ms or len(self.frames) >= self.max_frames:
                done = self.flush()
                result = done or result
        return result

    def flush(self) -> bytes | None:
        """Force end of utterance (client pressed 'stop')."""
        utterance = b"".join(self.frames) if self.in_speech and self.speech_ms >= self.min_speech_ms else None
        self._reset()
        self.preroll.clear()
        return utterance


_DONE = object()


class _Err:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


async def iterate_in_thread(iterable: Iterable[T], maxsize: int = 64) -> AsyncIterator[T]:
    """Consume a blocking iterator (LLM token stream, TTS byte stream) from asyncio
    without blocking the event loop, preserving streaming."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize)

    def put(item) -> None:
        asyncio.run_coroutine_threadsafe(q.put(item), loop).result()

    def worker() -> None:
        try:
            for item in iterable:
                put(item)
            put(_DONE)
        except BaseException as e:  # noqa: BLE001 - forwarded to the consumer
            put(_Err(e))

    fut = loop.run_in_executor(None, worker)
    while True:
        item = await q.get()
        if item is _DONE:
            break
        if isinstance(item, _Err):
            raise item.exc
        yield item
    await fut
