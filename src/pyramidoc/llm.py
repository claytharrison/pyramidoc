from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Any

import httpx

from .config import Config


class LLMError(RuntimeError):
    pass


class RateLimiter:
    def __init__(self, rate_per_min: float):
        self.rate = rate_per_min
        self.window = 60.0
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            while self._timestamps and self._timestamps[0] <= now - self.window:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.rate:
                sleep_for = self._timestamps[0] + self.window - now
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                now = time.monotonic()
                while self._timestamps and self._timestamps[0] <= now - self.window:
                    self._timestamps.popleft()
            self._timestamps.append(time.monotonic())


class LLMClient:
    def __init__(self, config: Config, *, max_concurrency: int = 6, max_retries: int = 6,
                 rpm: float | None = None):
        self.config = config
        self.max_retries = max_retries
        self._sem = asyncio.Semaphore(max_concurrency)
        rate = rpm if rpm is not None else float(os.environ.get("PYRAMIDOC_RPM", "25"))
        self._limiter = RateLimiter(rate)
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=httpx.Timeout(180.0, connect=30.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            await self._limiter.acquire()
            try:
                async with self._sem:
                    r = await self._client.post(path, json=payload)
                if r.status_code == 429 or r.status_code >= 500:
                    raise LLMError(f"status {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last_exc = e
                wait = min(2.0**attempt, 40.0)
                await asyncio.sleep(wait)
        raise LLMError(f"request failed after {self.max_retries} retries: {last_exc}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.config.embed_model, "input": texts}
        data = await self._post("/v1/embeddings", payload)
        return [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        model: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model or self.config.chat_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = await self._post("/v1/chat/completions", payload)
        return data["choices"][0]["message"].get("content") or ""

    async def describe_image(self, b64_png: str, prompt: str, *, max_tokens: int = 512) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                ],
            }
        ]
        model = self.config.vision_model or self.config.chat_model
        return await self.chat(messages, max_tokens=max_tokens, model=model)
