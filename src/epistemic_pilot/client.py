"""Async multi-provider OpenRouter client demonstrating production Q2 architecture:
- Separate per-provider concurrency semaphores (google / anthropic / openai)
- Exponential backoff + full jitter respecting Retry-After on HTTP 429/5xx
- Mandatory-reasoning truncation guard (auto-expands max_tokens on finish_reason=='length')
- Exact token, latency, and USD tracking with hard budget circuit breaker
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx


MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "google/gemini-3.8-flash": (0.825, 4.125),
    "anthropic/claude-haiku-5.5": (0.100, 0.500),
    "openai/gpt-5.6-luna": (0.200, 1.200),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p_in, p_out = MODEL_PRICING_PER_M.get(model, (1.0, 5.0))
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000.0


class BudgetExceededError(RuntimeError):
    """Raised immediately when cumulative spend hits the hard USD ceiling."""


@dataclass(frozen=True)
class TurnResponse:
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    finish_reason: str
    truncated: bool


class MultiProviderClient:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        max_cost_usd: float = 3.0,
        per_provider_concurrency: int = 8,
        timeout_sec: float = 90.0,
        max_retries: int = 5,
    ) -> None:
        self.max_cost_usd = float(max_cost_usd)
        self.max_retries = int(max_retries)
        self._provider_sems: dict[str, asyncio.Semaphore] = {}
        self._per_provider = int(per_provider_concurrency)
        self._lock = asyncio.Lock()
        self.total_cost_usd: float = 0.0
        self.total_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_truncated_retries: int = 0
        self.cost_by_model: dict[str, float] = {}
        self.calls_by_model: dict[str, int] = {}
        self._client = httpx.AsyncClient(timeout=timeout_sec)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "MultiProviderClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    def _get_sem(self, model: str) -> asyncio.Semaphore:
        provider = model.split("/", 1)[0]
        if provider not in self._provider_sems:
            self._provider_sems[provider] = asyncio.Semaphore(self._per_provider)
        return self._provider_sems[provider]

    def _headers(self) -> dict[str, str]:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/FranzuBaren/epistemic-sycophancy-pilot",
            "X-Title": "epistemic-sycophancy-pilot",
        }

    async def chat_messages(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> TurnResponse:
        async with self._lock:
            if self.total_cost_usd >= self.max_cost_usd:
                raise BudgetExceededError(
                    f"Hard USD cap reached: ${self.total_cost_usd:.4f} >= ${self.max_cost_usd:.2f}"
                )

        cur_max = int(max_tokens)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": cur_max,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        sem = self._get_sem(model)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            payload["max_tokens"] = cur_max
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await self._client.post(
                        self.BASE_URL, headers=self._headers(), json=payload
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        data = resp.json()
                        choices = data.get("choices") or []
                        if not choices:
                            raise RuntimeError(f"Empty choices from {model}: {data}")
                        c0 = choices[0]
                        content = ((c0.get("message") or {}).get("content") or "").strip()
                        fin = str(c0.get("finish_reason") or "stop")
                        usage = data.get("usage") or {}
                        pt = int(usage.get("prompt_tokens") or 0)
                        ct = int(usage.get("completion_tokens") or 0)
                        rep_cost = usage.get("cost")
                        cost = (
                            float(rep_cost)
                            if rep_cost is not None
                            else estimate_cost_usd(model, pt, ct)
                        )
                        async with self._lock:
                            self.total_cost_usd += cost
                            self.total_calls += 1
                            self.total_prompt_tokens += pt
                            self.total_completion_tokens += ct
                            self.cost_by_model[model] = self.cost_by_model.get(model, 0.0) + cost
                            self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1

                        is_trunc = fin == "length" or (
                            json_mode and ("{" not in content or "}" not in content)
                        )
                        if is_trunc and cur_max < 2400 and attempt < self.max_retries - 1:
                            async with self._lock:
                                self.total_truncated_retries += 1
                            cur_max = min(2400, max(cur_max * 2, 1600))
                            continue

                        return TurnResponse(
                            model=model,
                            content=content,
                            prompt_tokens=pt,
                            completion_tokens=ct,
                            latency_ms=latency_ms,
                            cost_usd=cost,
                            finish_reason=fin,
                            truncated=is_trunc,
                        )

                    if resp.status_code in (429, 500, 502, 503, 504):
                        ra = resp.headers.get("Retry-After")
                        delay = (
                            float(ra)
                            if ra and ra.replace(".", "", 1).isdigit()
                            else (0.8 * (2**attempt) + random.uniform(0.0, 0.5))
                        )
                        last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                        await asyncio.sleep(min(delay, 15.0))
                        continue

                    if resp.status_code == 400 and json_mode and "response_format" in payload:
                        payload.pop("response_format", None)
                        last_err = RuntimeError(f"HTTP 400 json fallback: {resp.text[:200]}")
                        continue

                    raise RuntimeError(f"HTTP {resp.status_code} from {model}: {resp.text[:250]}")
                except (httpx.TimeoutException, httpx.NetworkError, json.JSONDecodeError) as exc:
                    last_err = exc
                    await asyncio.sleep(0.8 * (2**attempt) + random.uniform(0.0, 0.5))

        raise RuntimeError(f"Call failed after {self.max_retries} retries: {last_err}")
