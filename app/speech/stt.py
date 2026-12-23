"""Speech-to-text with faster-whisper.

Two model instances: a larger one for offline ingestion (accuracy, timestamps) and a
small English one for the voice loop (latency). Both load lazily.
Uses system `ffmpeg`/`ffprobe` when available, with PyAV fallback so Windows works out of the box.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import get_settings


@dataclass
class Segment:
    start: float
    end: float
    text: str


def to_wav_16k_mono(src: str | Path, dst: str | Path) -> None:
    """Normalise any audio/video container to 16 kHz mono WAV (what Whisper expects)."""
    if ffmpeg := shutil.which("ffmpeg"):
        subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                        "-vn", "-ac", "1", "-ar", "16000", str(dst)], check=True)
        return

    import av

    with av.open(str(src)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError(f"no audio stream found in {src}")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        with wave.open(str(dst), "wb") as wav_out:
            wav_out.setnchannels(1)
            wav_out.setsampwidth(2)
            wav_out.setframerate(16000)
            for frame in container.decode(audio_stream):
                for resampled in resampler.resample(frame):
                    wav_out.writeframes(bytes(resampled.planes[0]))
            for resampled in resampler.resample(None):
                wav_out.writeframes(bytes(resampled.planes[0]))


def probe_duration_s(path: str | Path) -> float:
    if ffprobe := shutil.which("ffprobe"):
        out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
        return float(out.stdout.strip() or 0)

    import av

    with av.open(str(path)) as container:
        if container.duration:
            return float(container.duration / av.time_base)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream and audio_stream.duration and audio_stream.time_base:
            return float(audio_stream.duration * audio_stream.time_base)
        if audio_stream:
            samples = sum(frame.samples for frame in container.decode(audio_stream))
            rate = audio_stream.sample_rate or 16000
            return samples / rate
    return 0.0


def _read_wav_16k_mono_f32(path: str | Path) -> np.ndarray | None:
    """Read a 16 kHz mono 16-bit PCM WAV directly, bypassing PyAV/faster-whisper decode_audio."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
                return None
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return None
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _load_audio_f32(path: str | Path) -> np.ndarray:
    """Load any audio file as 16 kHz mono float32 without hitting faster-whisper's av.open call."""
    if str(path).lower().endswith(".wav"):
        audio = _read_wav_16k_mono_f32(path)
        if audio is not None:
            return audio
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        to_wav_16k_mono(path, wav)
        audio = _read_wav_16k_mono_f32(wav)
        if audio is None:
            raise ValueError(f"failed to read normalized 16 kHz mono WAV for {path}")
        return audio


class WhisperSTT:
    def __init__(self, model_size: str):
        from faster_whisper import WhisperModel
        s = get_settings()
        self.model = WhisperModel(model_size, device=s.whisper_device, compute_type=s.whisper_compute_type)

    def transcribe_file(self, path: str | Path, language: str | None = None) -> tuple[list[Segment], dict]:
        # Pass float32 PCM directly: faster-whisper 1.2.1 calls av.open(..., metadata_errors="ignore"),
        # which raises TypeError on PyAV 19+.
        audio = _load_audio_f32(path)
        segments, info = self.model.transcribe(audio, language=language, beam_size=5,
                                               vad_filter=True, condition_on_previous_text=False)
        segs = [Segment(s.start, s.end, s.text.strip()) for s in segments]  # generator -> runs here
        return segs, {"language": info.language, "duration_s": info.duration}

    def transcribe_pcm16(self, pcm: bytes, sample_rate: int = 16000) -> str:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16000:  # cheap linear resample; client should send 16 kHz
            n = int(len(audio) * 16000 / sample_rate)
            audio = np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio)
        segments, _ = self.model.transcribe(audio.astype(np.float32), beam_size=1, vad_filter=False,
                                            without_timestamps=True)
        return " ".join(s.text.strip() for s in segments).strip()

    def transcribe_upload(self, data: bytes) -> str:
        """Question-as-voice: arbitrary audio container -> text."""
        with tempfile.TemporaryDirectory() as tmp:
            src, wav = os.path.join(tmp, "in"), os.path.join(tmp, "in.wav")
            Path(src).write_bytes(data)
            to_wav_16k_mono(src, wav)
            segs, _ = self.transcribe_file(wav)
        return " ".join(s.text for s in segs).strip()


@lru_cache
def get_ingest_stt() -> WhisperSTT:
    return WhisperSTT(get_settings().whisper_model)


@lru_cache
def get_realtime_stt() -> WhisperSTT:
    return WhisperSTT(get_settings().whisper_realtime_model)
