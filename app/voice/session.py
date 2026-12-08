"""Voice loop over a WebSocket: mic PCM -> endpointing -> STT -> retrieval+LLM (streamed)
-> sentence buffer -> streaming TTS -> speaker. LLM and TTS run concurrently, so the
first sentence is spoken while the rest is still being generated (target: < 2 s).

Wire protocol
  client -> server  binary: PCM16 mono 16 kHz frames
                    text:   {"type": "flush"}  force end of utterance (push-to-talk release)
                            {"type": "interrupt"} stop current reply (barge-in)
  server -> client  text:   {"type": "transcript"|"token"|"citations"|"metrics"|"done"|"error", ...}
                    binary: PCM16 mono audio at `sample_rate` from the "ready" message
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect

from app.core.schemas import QueryInput
from app.core.timing import StageTimer
from app.query.citations import strip_markers
from app.query.pipeline import QueryPipeline
from app.speech.stt import get_realtime_stt
from app.speech.tts import get_tts
from app.voice.streaming import Endpointer, SentenceBuffer, iterate_in_thread

log = logging.getLogger(__name__)


class VoiceSession:
    def __init__(self, ws: WebSocket, owner: str) -> None:
        self.ws, self.owner = ws, owner
        self.pipeline = QueryPipeline(voice_mode=True)
        self.stt, self.tts = get_realtime_stt(), get_tts()
        self.endpointer = Endpointer()
        self.turn: asyncio.Task | None = None

    async def run(self) -> None:
        await self.ws.accept()
        await self.ws.send_json({"type": "ready", "sample_rate": self.tts.sample_rate})
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                utterance = None
                if msg.get("bytes"):
                    utterance = self.endpointer.feed(msg["bytes"])
                elif msg.get("text"):
                    ctrl = json.loads(msg["text"])
                    if ctrl.get("type") == "flush":
                        utterance = self.endpointer.flush()
                    elif ctrl.get("type") == "interrupt":
                        self._cancel_turn()
                if utterance:
                    self._cancel_turn()  # new question = barge-in on the old answer
                    self.turn = asyncio.create_task(self._handle_turn(utterance))
        except WebSocketDisconnect:
            pass
        finally:
            self._cancel_turn()

    def _cancel_turn(self) -> None:
        if self.turn and not self.turn.done():
            self.turn.cancel()

    async def _handle_turn(self, pcm: bytes) -> None:
        timer = StageTimer()
        try:
            with timer.stage("stt"):
                question = await asyncio.to_thread(self.stt.transcribe_pcm16, pcm, 16000)
            if not question:
                return
            await self.ws.send_json({"type": "transcript", "text": question})
            sentences: asyncio.Queue[str | None] = asyncio.Queue()

            async def produce() -> None:
                buf = SentenceBuffer()
                try:
                    events = self.pipeline.stream(QueryInput(owner=self.owner, question=question), timer)
                    async for ev in iterate_in_thread(events):
                        if ev["type"] == "token":
                            await self.ws.send_json(ev)
                            for s in buf.push(ev["text"]):
                                await sentences.put(s)
                        elif ev["type"] == "citations":
                            await self.ws.send_json(ev)
                    for s in buf.flush():
                        await sentences.put(s)
                finally:
                    await sentences.put(None)

            async def speak() -> None:
                while (sentence := await sentences.get()) is not None:
                    spoken = strip_markers(sentence)
                    if not spoken:
                        continue
                    async for audio in iterate_in_thread(self.tts.stream(spoken)):
                        if "first_audio" not in timer.timings_ms:
                            timer.mark("first_audio")
                            await self.ws.send_json({"type": "metrics", "first_audio_ms":
                                                     timer.timings_ms["first_audio"]})
                        await self.ws.send_bytes(audio)

            await asyncio.gather(produce(), speak())
            await self.ws.send_json({"type": "done", "timings_ms": timer.total()})
        except asyncio.CancelledError:
            try:
                await self.ws.send_json({"type": "interrupted"})
            except Exception as exc:  # noqa: BLE001
                log.debug("Could not send interrupted notice: %s", exc)
            raise
        except Exception as e:
            log.exception("voice turn failed")
            await self.ws.send_json({"type": "error", "message": str(e)})
