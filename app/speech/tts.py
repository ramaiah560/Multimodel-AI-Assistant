"""Streaming text-to-speech. Every engine yields raw PCM16 mono chunks so the voice
loop can forward audio the moment the first bytes exist."""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import shutil
import subprocess
import sys
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)


def _resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate == dst_rate or not pcm:
        return pcm
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_out = max(1, int(len(arr) * dst_rate / src_rate))
    x_old = np.arange(len(arr))
    x_new = np.linspace(0, len(arr) - 1, n_out) if len(arr) > 1 else np.zeros(n_out)
    out = np.interp(x_new, x_old, arr)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


class TTS(ABC):
    sample_rate: int

    @abstractmethod
    def stream(self, text: str) -> Iterator[bytes]:
        """Yield PCM16 little-endian mono audio at self.sample_rate."""

    def synthesize_wav(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            for chunk in self.stream(text):
                w.writeframes(chunk)
        return buf.getvalue()


class LocalTTS(TTS):
    """Zero-key local TTS using Windows SAPI5 or espeak-ng/espeak on Linux/macOS."""

    def __init__(self, target_rate: int = 24000) -> None:
        self.sample_rate = target_rate

    def stream(self, text: str) -> Iterator[bytes]:
        if sys.platform == "win32":
            pcm = self._speak_windows_sapi(text)
            for i in range(0, len(pcm), 4096):
                yield pcm[i:i + 4096]
            return

        bin_name = shutil.which("espeak-ng") or shutil.which("espeak")
        if not bin_name:
            raise RuntimeError("No local TTS binary (espeak-ng/espeak) found; configure piper or edge TTS")
        raw = subprocess.check_output([bin_name, "--stdout", text])
        with wave.open(io.BytesIO(raw), "rb") as w:
            pcm = w.readframes(w.getnframes())
            pcm = _resample_pcm16(pcm, w.getframerate(), self.sample_rate)
        for i in range(0, len(pcm), 4096):
            yield pcm[i:i + 4096]

    def _speak_windows_sapi(self, text: str) -> bytes:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            mem = win32com.client.Dispatch("SAPI.SpMemoryStream")
            fmt = mem.Format
            fmt.Type = 22  # SAFT22kHz16BitMono
            mem.Format = fmt
            voice.AudioOutputStream = mem
            voice.Speak(text)
            raw = bytes(mem.GetData())
            return _resample_pcm16(raw, 22050, self.sample_rate)
        finally:
            pythoncom.CoUninitialize()


class EdgeTTS(TTS):
    """Free neural TTS via edge-tts (no API key), falling back to LocalTTS if offline."""

    def __init__(self) -> None:
        s = get_settings()
        self.voice = s.edge_tts_voice
        self.sample_rate = 24000
        self._fallback = LocalTTS(target_rate=self.sample_rate)

    def stream(self, text: str) -> Iterator[bytes]:
        try:
            mp3_bytes = asyncio.run(self._fetch_mp3(text))
            yield from self._decode_mp3_to_pcm(mp3_bytes)
        except Exception as exc:  # noqa: BLE001
            log.warning("EdgeTTS failed (%s); falling back to local TTS", exc)
            yield from self._fallback.stream(text)

    async def _fetch_mp3(self, text: str) -> bytes:
        import edge_tts

        comm = edge_tts.Communicate(text, self.voice)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    def _decode_mp3_to_pcm(self, mp3_bytes: bytes) -> Iterator[bytes]:
        import av

        with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
            stream = next(s for s in container.streams if s.type == "audio")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=self.sample_rate)
            buf = bytearray()
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    buf.extend(bytes(out.planes[0]))
                    while len(buf) >= 4096:
                        yield bytes(buf[:4096])
                        del buf[:4096]
            for out in resampler.resample(None):
                buf.extend(bytes(out.planes[0]))
            if buf:
                yield bytes(buf)


class GeminiTTS(TTS):
    """Gemini 3.8 Flash-Lite TTS via Interactions API (24 kHz PCM16)."""

    def __init__(self) -> None:
        from google import genai
        s = get_settings()
        self.client = genai.Client(api_key=s.resolved_gemini_key, http_options={"api_version": "v1beta"})
        self.sample_rate = 24000
        self.voice = s.tts_voice if s.tts_voice != "alloy" else "Kore"

    def stream(self, text: str) -> Iterator[bytes]:
        stream = self.client.interactions.create(
            model="gemini-3.8-flash-lite-tts",
            input=[{"type": "user_input", "content": [{"type": "text", "text": text}]}],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": self.voice}]},
            stream=True,
            store=False,
        )
        for event in stream:
            if getattr(event, "event_type", None) == "step.delta":
                delta = getattr(event, "delta", None)
                if getattr(delta, "type", None) == "audio" and getattr(delta, "data", None):
                    yield base64.b64decode(delta.data)


class OpenAITTS(TTS):
    def __init__(self) -> None:
        from openai import OpenAI
        s = get_settings()
        self.client = OpenAI(api_key=s.openai_api_key)
        self.model, self.voice, self.sample_rate = s.tts_model, s.tts_voice, 24000

    def stream(self, text: str) -> Iterator[bytes]:
        with self.client.audio.speech.with_streaming_response.create(
                model=self.model, voice=self.voice, input=text, response_format="pcm") as resp:
            yield from resp.iter_bytes(chunk_size=4096)


class PiperTTS(TTS):
    """Fully local. `piper --output-raw` writes PCM16 at the voice model's rate."""

    def __init__(self) -> None:
        s = get_settings()
        if not s.piper_model_path:
            raise ValueError("PIPER_MODEL_PATH is required for tts_provider=piper")
        self.cmd = [s.piper_binary, "--model", s.piper_model_path, "--output-raw"]
        self.sample_rate = s.piper_sample_rate

    def stream(self, text: str) -> Iterator[bytes]:
        proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
        assert proc.stdin and proc.stdout
        proc.stdin.write(text.encode() + b"\n")
        proc.stdin.close()
        while chunk := proc.stdout.read(4096):
            yield chunk
        proc.wait()


class ElevenLabsTTS(TTS):
    def __init__(self) -> None:
        import httpx
        s = get_settings()
        self.http = httpx.Client(timeout=30)
        self.key, self.voice, self.model = s.elevenlabs_api_key, s.elevenlabs_voice_id, s.elevenlabs_model
        self.sample_rate = 24000

    def stream(self, text: str) -> Iterator[bytes]:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice}/stream"
        with self.http.stream("POST", url, params={"output_format": "pcm_24000"},
                              headers={"xi-api-key": self.key or ""},
                              json={"text": text, "model_id": self.model}) as r:
            r.raise_for_status()
            yield from r.iter_bytes(4096)


@lru_cache
def get_tts() -> TTS:
    provider = get_settings().tts_provider
    providers = {
        "edge": EdgeTTS,
        "local": LocalTTS,
        "gemini": GeminiTTS,
        "openai": OpenAITTS,
        "piper": PiperTTS,
        "elevenlabs": ElevenLabsTTS,
    }
    if provider not in providers:
        raise ValueError(f"unknown TTS provider: {provider}")
    return providers[provider]()
