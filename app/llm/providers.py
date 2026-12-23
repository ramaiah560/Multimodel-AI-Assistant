"""Concrete LLM providers.

Supports open-source / free-tier APIs (Groq multimodal Qwen, Google Gemini Interactions API)
with automatic fallback, as well as OpenAI, OpenAI-compatible (vLLM / Ollama / LM Studio),
and Anthropic.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from functools import lru_cache

from app.config import Settings, get_settings
from app.core.observability import record_llm_usage
from app.llm.base import LLM, ImagePart, Part, TextPart

log = logging.getLogger(__name__)


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    code = getattr(exc, "status_code", None)
    return code in (429, 500, 502, 503, 504) or any(
        tok in msg for tok in ("429", "rate limit", "rate_limit", "503", "temporarily unavailable")
    )


class OpenAIChat(LLM):
    def __init__(self, model: str, api_key: str | None, base_url: str | None = None, provider: str = "openai"):
        from openai import OpenAI
        self.model = model
        self.provider = provider
        self.client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)

    @staticmethod
    def _content(parts: list[Part]) -> list[dict]:
        out: list[dict] = []
        for p in parts:
            if isinstance(p, TextPart):
                out.append({"type": "text", "text": p.text})
            else:
                out.append({"type": "image_url",
                            "image_url": {"url": f"data:{p.mime};base64,{p.b64}", "detail": "high"}})
        return out

    def _messages(self, system: str, parts: list[Part]) -> list[dict]:
        return [{"role": "system", "content": system},
                {"role": "user", "content": self._content(parts)}]

    def complete(self, system, parts, max_tokens=1024, temperature=0.2) -> str:
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=self._messages(system, parts),
                    max_tokens=max_tokens, temperature=temperature)
                usage = getattr(r, "usage", None)
                record_llm_usage(
                    self.provider, self.model, "complete", (time.perf_counter() - t0) * 1000,
                    input_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                )
                return r.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                if attempt < 2 and _is_retryable(exc):
                    time.sleep(0.8 * (attempt + 1))
                    continue
                record_llm_usage(
                    self.provider, self.model, "complete", (time.perf_counter() - t0) * 1000,
                    ok=False, error_type=type(exc).__name__,
                )
                raise
        assert last_exc is not None
        raise last_exc

    def stream(self, system, parts, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        t0 = time.perf_counter()
        in_tok = out_tok = None
        ok = True
        err_type = None
        try:
            try:
                stream = self.client.chat.completions.create(
                    model=self.model, messages=self._messages(system, parts),
                    max_tokens=max_tokens, temperature=temperature, stream=True,
                    stream_options={"include_usage": True})
            except Exception as exc:
                if "stream_options" not in str(exc).lower():
                    raise
                stream = self.client.chat.completions.create(
                    model=self.model, messages=self._messages(system, parts),
                    max_tokens=max_tokens, temperature=temperature, stream=True)
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    in_tok = getattr(usage, "prompt_tokens", in_tok)
                    out_tok = getattr(usage, "completion_tokens", out_tok)
                if chunk.choices and (delta := chunk.choices[0].delta.content):
                    yield delta
        except Exception as exc:
            ok = False
            err_type = type(exc).__name__
            raise
        finally:
            record_llm_usage(
                self.provider, self.model, "stream", (time.perf_counter() - t0) * 1000,
                input_tokens=in_tok, output_tokens=out_tok, ok=ok, error_type=err_type,
            )


class AnthropicChat(LLM):
    def __init__(self, model: str, api_key: str | None):
        from anthropic import Anthropic
        self.model = model
        self.client = Anthropic(api_key=api_key)

    @staticmethod
    def _content(parts: list[Part]) -> list[dict]:
        out: list[dict] = []
        for p in parts:
            if isinstance(p, TextPart):
                out.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                out.append({"type": "image",
                            "source": {"type": "base64", "media_type": p.mime, "data": p.b64}})
        return out

    def complete(self, system, parts, max_tokens=1024, temperature=0.2) -> str:
        t0 = time.perf_counter()
        try:
            r = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=temperature,
                                            system=system,
                                            messages=[{"role": "user", "content": self._content(parts)}])
            usage = getattr(r, "usage", None)
            record_llm_usage(
                "anthropic", self.model, "complete", (time.perf_counter() - t0) * 1000,
                input_tokens=getattr(usage, "input_tokens", None),
                output_tokens=getattr(usage, "output_tokens", None),
            )
            return "".join(b.text for b in r.content if b.type == "text")
        except Exception as exc:
            record_llm_usage("anthropic", self.model, "complete", (time.perf_counter() - t0) * 1000,
                             ok=False, error_type=type(exc).__name__)
            raise

    def stream(self, system, parts, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        t0 = time.perf_counter()
        in_tok = out_tok = None
        ok = True
        err_type = None
        try:
            with self.client.messages.stream(model=self.model, max_tokens=max_tokens, temperature=temperature,
                                             system=system,
                                             messages=[{"role": "user", "content": self._content(parts)}]) as s:
                yield from s.text_stream
                final = s.get_final_message()
                usage = getattr(final, "usage", None)
                in_tok = getattr(usage, "input_tokens", None)
                out_tok = getattr(usage, "output_tokens", None)
        except Exception as exc:
            ok = False
            err_type = type(exc).__name__
            raise
        finally:
            record_llm_usage("anthropic", self.model, "stream", (time.perf_counter() - t0) * 1000,
                             input_tokens=in_tok, output_tokens=out_tok, ok=ok, error_type=err_type)


class GeminiChat(LLM):
    """Google Gemini via the Interactions API (v1beta for inline multimodal inputs)."""

    def __init__(self, model: str, api_key: str | None):
        from google import genai
        self.model = model
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

    @staticmethod
    def _input(parts: list[Part]) -> list[dict]:
        out: list[dict] = []
        for p in parts:
            if isinstance(p, TextPart):
                out.append({"type": "text", "text": p.text})
            else:
                out.append({"type": "image", "data": p.b64, "mime_type": p.mime})
        return out

    def complete(self, system, parts, max_tokens=1024, temperature=0.2) -> str:
        t0 = time.perf_counter()
        try:
            r = self.client.interactions.create(
                model=self.model,
                system_instruction=system,
                input=self._input(parts),
                generation_config={"max_output_tokens": max_tokens},
                store=False,
            )
            usage = getattr(r, "usage", None) or getattr(r, "usage_metadata", None)
            record_llm_usage(
                "gemini", self.model, "complete", (time.perf_counter() - t0) * 1000,
                input_tokens=getattr(usage, "input_tokens", None) or getattr(usage, "prompt_token_count", None),
                output_tokens=getattr(usage, "output_tokens", None) or getattr(usage, "candidates_token_count", None),
            )
            return r.output_text or ""
        except Exception as exc:
            record_llm_usage("gemini", self.model, "complete", (time.perf_counter() - t0) * 1000,
                             ok=False, error_type=type(exc).__name__)
            raise

    def stream(self, system, parts, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        t0 = time.perf_counter()
        in_tok = out_tok = None
        ok = True
        err_type = None
        try:
            s = self.client.interactions.create(
                model=self.model,
                system_instruction=system,
                input=self._input(parts),
                generation_config={"max_output_tokens": max_tokens},
                stream=True,
                store=False,
            )
            for event in s:
                usage = getattr(event, "usage", None) or getattr(event, "usage_metadata", None)
                if usage is not None:
                    in_tok = getattr(usage, "input_tokens", None) or getattr(usage, "prompt_token_count", in_tok)
                    out_tok = getattr(usage, "output_tokens", None) or getattr(usage, "candidates_token_count", out_tok)
                if getattr(event, "event_type", None) == "step.delta":
                    delta = getattr(event, "delta", None)
                    if getattr(delta, "type", None) == "text" and getattr(delta, "text", None):
                        yield delta.text
        except Exception as exc:
            ok = False
            err_type = type(exc).__name__
            raise
        finally:
            record_llm_usage("gemini", self.model, "stream", (time.perf_counter() - t0) * 1000,
                             input_tokens=in_tok, output_tokens=out_tok, ok=ok, error_type=err_type)


class FallbackLLM(LLM):
    """Calls primary LLM and automatically falls back on API/quota/modality errors."""

    def __init__(self, primary: LLM, fallback: LLM):
        self.primary = primary
        self.fallback = fallback

    def complete(self, system, parts, max_tokens=1024, temperature=0.2) -> str:
        try:
            return self.primary.complete(system, parts, max_tokens=max_tokens, temperature=temperature)
        except Exception as exc:  # noqa: BLE001
            log.warning("Primary LLM failed (%s); falling back to secondary provider", exc)
            return self.fallback.complete(system, parts, max_tokens=max_tokens, temperature=temperature)

    def stream(self, system, parts, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        yielded = False
        try:
            for chunk in self.primary.stream(system, parts, max_tokens=max_tokens, temperature=temperature):
                yielded = True
                yield chunk
        except Exception as exc:
            if yielded:
                raise
            log.warning("Primary LLM stream failed (%s); falling back to secondary provider", exc)
            yield from self.fallback.stream(system, parts, max_tokens=max_tokens, temperature=temperature)


def _has_credentials(provider: str, s: Settings) -> bool:
    if provider == "groq":
        return bool((s.groq_api_key or "").strip())
    if provider in ("gemini", "google_genai", "google"):
        return bool(s.resolved_gemini_key)
    if provider == "openai":
        return bool((s.openai_api_key or "").strip())
    if provider == "anthropic":
        return bool((s.anthropic_api_key or "").strip())
    if provider == "openai_compatible":
        return bool((s.openai_base_url or "").strip())
    return False


def _build(provider: str, model: str, s: Settings | None = None) -> LLM:
    s = s or get_settings()
    if provider == "groq":
        return OpenAIChat(model, s.groq_api_key, s.groq_base_url, provider="groq")
    if provider in ("gemini", "google_genai", "google"):
        return GeminiChat(model, s.resolved_gemini_key)
    if provider == "anthropic":
        return AnthropicChat(model, s.anthropic_api_key)
    if provider == "openai":
        return OpenAIChat(model, s.openai_api_key, provider="openai")
    if provider == "openai_compatible":
        return OpenAIChat(model, s.openai_api_key, s.openai_base_url, provider="openai_compatible")
    raise ValueError(f"unknown LLM provider: {provider}")


def _build_tier(provider: str, model: str, fb_provider: str | None, fb_model: str | None) -> LLM:
    s = get_settings()
    has_primary = _has_credentials(provider, s)
    has_fb = bool(fb_provider and fb_model and _has_credentials(fb_provider, s))

    if not has_primary and has_fb:
        assert fb_provider and fb_model
        return _build(fb_provider, fb_model, s)

    primary = _build(provider, model, s)
    if has_fb and (fb_provider != provider or fb_model != model):
        assert fb_provider and fb_model
        return FallbackLLM(primary, _build(fb_provider, fb_model, s))
    return primary


@lru_cache
def get_answer_llm() -> LLM:
    s = get_settings()
    return _build_tier(s.llm_provider, s.llm_model, s.fallback_llm_provider, s.fallback_llm_model)


@lru_cache
def get_vision_llm() -> LLM:
    s = get_settings()
    return _build_tier(s.vision_provider, s.vision_model, s.fallback_vision_provider, s.fallback_vision_model)
