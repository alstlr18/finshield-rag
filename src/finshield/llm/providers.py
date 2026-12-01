"""Multi-provider LLM & Embedding router with caching and model routing."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import requests
from google import genai
from google.genai import types as genai_types
from openai import OpenAI

from finshield.config import Settings, get_settings

GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemma-4-26b-a4b-it",
)

COMPLEX_KEYWORDS = (
    "비교",
    "법률",
    "법령",
    "조항",
    "위반",
    "면책",
    "분석",
    "전략",
    "포트폴리오",
    "차이점",
    "표로",
)


@dataclass(frozen=True)
class LLMResponse:
    """Structured response metadata from an LLM call."""

    text: str
    provider: str
    model: str
    latency_ms: float
    cached: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None


class Embedder(Protocol):
    """Protocol for embedding backends (Gemini, OpenAI, or mock in tests)."""

    def embed_documents(self, texts: list[str], batch_size: int = 50) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class ResponseCache:
    """Simple SHA-256 keyed in-memory response cache to prevent duplicate LLM calls."""

    def __init__(self) -> None:
        self._store: dict[str, LLMResponse] = {}

    @staticmethod
    def make_key(provider: str, model: str, system_prompt: str, user_prompt: str, temp: float) -> str:
        raw = f"{provider}|{model}|{temp:.2f}|{system_prompt}|{user_prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        hit = self._store.get(key)
        if hit is None:
            return None
        return LLMResponse(
            text=hit.text,
            provider=hit.provider,
            model=hit.model,
            latency_ms=0.0,
            cached=True,
            input_tokens=0,
            output_tokens=0,
        )

    def set(self, key: str, response: LLMResponse) -> None:
        self._store[key] = response


class MultiProviderEmbedder:
    """Unified batch document and query embedder supporting Gemini and OpenAI."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.embedding_provider
        self._gemini_client: genai.Client | None = None
        self._openai_client: OpenAI | None = None

    def _get_gemini(self) -> genai.Client:
        if self._gemini_client is None:
            if not self.settings.google_api_key:
                raise ValueError("GOOGLE_API_KEY가 .env에 설정되어 있지 않습니다.")
            self._gemini_client = genai.Client(api_key=self.settings.google_api_key)
        return self._gemini_client

    def _get_openai(self) -> OpenAI:
        if self._openai_client is None:
            if not self.settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY가 .env에 설정되어 있지 않습니다.")
            self._openai_client = OpenAI(api_key=self.settings.openai_api_key)
        return self._openai_client

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 50,
        *,
        sleep_seconds: float = 0.0,
    ) -> np.ndarray:
        """Embed multiple documents in batches, returning float32 array (N, D)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            if self.provider == "gemini":
                client = self._get_gemini()
                resp = client.models.embed_content(
                    model=self.settings.gemini_embedding_model,
                    contents=batch,
                    config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
                all_vectors.extend([list(e.values) for e in resp.embeddings])
            elif self.provider == "openai":
                client = self._get_openai()
                resp = client.embeddings.create(
                    model=self.settings.openai_embedding_model,
                    input=batch,
                )
                all_vectors.extend([list(d.embedding) for d in resp.data])
            else:
                raise ValueError(f"Unsupported embedding provider: {self.provider}")

            if sleep_seconds > 0 and start + batch_size < len(texts):
                time.sleep(sleep_seconds)

        return np.asarray(all_vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string, returning float32 array (1, D)."""
        if self.provider == "gemini":
            client = self._get_gemini()
            resp = client.models.embed_content(
                model=self.settings.gemini_embedding_model,
                contents=query,
                config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
            vec = list(resp.embeddings[0].values)
        elif self.provider == "openai":
            client = self._get_openai()
            resp = client.embeddings.create(
                model=self.settings.openai_embedding_model,
                input=query,
            )
            vec = list(resp.data[0].embedding)
        else:
            raise ValueError(f"Unsupported embedding provider: {self.provider}")

        return np.asarray([vec], dtype=np.float32)


class MultiProviderLLM:
    """Unified LLM generator with model routing and response caching."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache: ResponseCache | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.llm_provider
        self.cache = cache or ResponseCache()
        self._gemini_client: genai.Client | None = None
        self._openai_client: OpenAI | None = None

    def select_model(
        self,
        user_prompt: str,
        tier: Literal["auto", "fast", "high"] = "auto",
    ) -> str:
        """Select model based on query complexity (Model Routing strategy)."""
        if tier == "auto":
            is_complex = len(user_prompt) > 400 or any(k in user_prompt for k in COMPLEX_KEYWORDS)
            effective_tier = "high" if is_complex else "fast"
        else:
            effective_tier = tier

        if self.provider == "gemini":
            # Default stays on flash-class model for free-tier reliability; overrideable via .env
            return self.settings.gemini_llm_model
        if self.provider == "openai":
            return "gpt-4o" if effective_tier == "high" else self.settings.openai_llm_model
        if self.provider == "openrouter":
            return self.settings.openrouter_default_model
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def generate(
        self,
        user_prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        model_override: str | None = None,
        tier: Literal["auto", "fast", "high"] = "auto",
        use_cache: bool = True,
    ) -> LLMResponse:
        """Generate a completion using the configured provider with optional caching."""
        model = model_override or self.select_model(user_prompt, tier=tier)
        cache_key = ResponseCache.make_key(self.provider, model, system_prompt, user_prompt, temperature)

        if use_cache:
            cached_resp = self.cache.get(cache_key)
            if cached_resp is not None:
                return cached_resp

        started = time.perf_counter()

        if self.provider == "gemini":
            if self._gemini_client is None:
                if not self.settings.google_api_key:
                    raise ValueError("GOOGLE_API_KEY가 .env에 설정되어 있지 않습니다.")
                self._gemini_client = genai.Client(
                    api_key=self.settings.google_api_key,
                    http_options=genai_types.HttpOptions(timeout=25000),
                )

            thinking_level = "MEDIUM" if tier == "high" else "LOW"
            base_config = genai_types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max(max_tokens, 4096),
                system_instruction=system_prompt or None,
                thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_level),
            )
            plain_config = genai_types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max(max_tokens, 4096),
                system_instruction=system_prompt or None,
            )
            candidates = [model] + [m for m in GEMINI_FALLBACK_MODELS if m != model]
            last_err: Exception | None = None
            resp = None
            used_model = model
            for cand in candidates:
                active_config = base_config
                for attempt in range(2):
                    try:
                        resp = self._gemini_client.models.generate_content(
                            model=cand,
                            contents=user_prompt,
                            config=active_config,
                        )
                        used_model = cand
                        break
                    except Exception as exc:
                        msg = str(exc)
                        if "INVALID_ARGUMENT" in msg and active_config is base_config:
                            active_config = plain_config
                            continue
                        is_transient = any(
                            code in msg
                            for code in (
                                "503",
                                "504",
                                "429",
                                "UNAVAILABLE",
                                "DEADLINE_EXCEEDED",
                                "NOT_FOUND",
                                "404",
                                "timed out",
                            )
                        )
                        if is_transient:
                            last_err = exc
                            if attempt == 0 and ("503" in msg or "429" in msg):
                                time.sleep(1.5)
                                continue
                            break
                        raise
                if resp is not None:
                    break
            if resp is None and last_err is not None:
                raise last_err
            model = used_model
            text = (resp.text or "").strip()
            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", None)
            out_tok = getattr(usage, "candidates_token_count", None)

        elif self.provider == "openai":
            if self._openai_client is None:
                if not self.settings.openai_api_key:
                    raise ValueError("OPENAI_API_KEY가 .env에 설정되어 있지 않습니다.")
                self._openai_client = OpenAI(api_key=self.settings.openai_api_key)

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            resp = self._openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (resp.choices[0].message.content or "").strip()
            usage = resp.usage
            in_tok = usage.prompt_tokens if usage else None
            out_tok = usage.completion_tokens if usage else None

        elif self.provider == "openrouter":
            if not self.settings.openrouter_api_key:
                raise ValueError("OPENROUTER_API_KEY가 .env에 설정되어 있지 않습니다.")
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            http_resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=60,
            )
            http_resp.raise_for_status()
            data = http_resp.json()
            text = (data["choices"][0]["message"]["content"] or "").strip()
            usage = data.get("usage", {})
            in_tok = usage.get("prompt_tokens")
            out_tok = usage.get("completion_tokens")
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        result = LLMResponse(
            text=text,
            provider=self.provider,
            model=model,
            latency_ms=latency_ms,
            cached=False,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
        if use_cache:
            self.cache.set(cache_key, result)
        return result
