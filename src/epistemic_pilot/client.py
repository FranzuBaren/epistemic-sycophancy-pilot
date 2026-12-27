"""Async multi-provider OpenRouter client for multi-turn evaluation runs:
- Independent per-provider concurrency semaphores (google / anthropic / openai)
- Sleep outside semaphore slots with AWS full jitter & RFC 9110 Retry-After support on HTTP 429/5xx
- Truncation guard (auto-expands max_tokens on finish_reason=='length' or incomplete JSON)
- Reservation-based USD budget circuit breaker (TOCTOU-safe across concurrent tasks and retries)
"""

from __future__ import annotations

import asyncio
import datetime as dt
import email.utils
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx


MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "google/gemini-3.8-flash": (0.750, 3.750),
    "anthropic/claude-haiku-5.5": (0.100, 0.500),
    "openai/gpt-5.6-luna": (0.200, 1.200),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p_in, p_out = MODEL_PRICING_PER_M.get(model, (1.0, 5.0))
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000.0


def parse_retry_after(header_value: str | None, max_delay: float = 60.0) -> float | None:
    """Parse RFC 9110 Retry-After header (numeric delta-seconds or HTTP-date)."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        secs = float(raw)
        return max(0.0, min(secs, max_delay))
    except ValueError:
        pass
    try:
        target = email.utils.parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=dt.timezone.utc)
        now = dt.datetime.now(dt.timezone.utc)
        delta = (target - now).total_seconds()
        return max(0.0, min(delta, max_delay))
    except (TypeError, ValueError, OverflowError):
        return None


def full_jitter_backoff(attempt: int, base_sec: float = 0.8, cap_sec: float = 60.0) -> float:
    """AWS-style full jitter: Uniform(0, min(cap_sec, base_sec * 2^attempt))."""
    upper = min(cap_sec, base_sec * (2**attempt))
    return random.uniform(0.0, upper)


class BudgetExceededError(RuntimeError):
    """Raised immediately when cumulative + reserved spend hits the hard USD ceiling."""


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
        per_provider_concurrency: int = 10,
        timeout_sec: float = 90.0,
        max_retries: int = 5,
    ) -> None:
        self.max_cost_usd = float(max_cost_usd)
        self.max_retries = int(max_retries)
        self._provider_sems: dict[str, asyncio.Semaphore] = {}
        self._per_provider = int(per_provider_concurrency)
        self._lock = asyncio.Lock()
        self.total_cost_usd: float = 0.0
        self._reserved_cost_usd: float = 0.0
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

    def _estimate_reservation(
        self, model: str, messages: list[dict[str, str]], max_tokens: int
    ) -> float:
        approx_prompt_toks = max(128, sum(len(m.get("content", "")) for m in messages) // 3)
        return estimate_cost_usd(model, approx_prompt_toks, max_tokens)

    async def _reserve_budget(self, reserve_usd: float) -> None:
        async with self._lock:
            if self.total_cost_usd + self._reserved_cost_usd + reserve_usd > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Hard USD cap would be exceeded: spent=${self.total_cost_usd:.4f} "
                    f"+ reserved=${self._reserved_cost_usd:.4f} + req=${reserve_usd:.4f} "
                    f"> cap=${self.max_cost_usd:.2f}"
                )
            self._reserved_cost_usd += reserve_usd

    async def _release_budget(self, reserve_usd: float) -> None:
        async with self._lock:
            self._reserved_cost_usd = max(0.0, self._reserved_cost_usd - reserve_usd)

    async def chat_messages(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = True,
        seed: int | None = None,
    ) -> TurnResponse:
        cur_max = int(max_tokens)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": cur_max,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if seed is not None:
            payload["seed"] = int(seed)

        sem = self._get_sem(model)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            payload["max_tokens"] = cur_max
            reserve_usd = self._estimate_reservation(model, messages, cur_max)
            await self._reserve_budget(reserve_usd)

            sleep_sec: float | None = None
            should_retry = False
            try:
                async with sem:
                    t0 = time.perf_counter()
                    resp = await self._client.post(
                        self.BASE_URL, headers=self._headers(), json=payload
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                await self._release_budget(reserve_usd)
                last_err = exc
                sleep_sec = full_jitter_backoff(attempt)
                should_retry = True
            except Exception:
                await self._release_budget(reserve_usd)
                raise

            if should_retry:
                if sleep_sec is not None:
                    await asyncio.sleep(sleep_sec)
                continue

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except json.JSONDecodeError as exc:
                    await self._release_budget(reserve_usd)
                    last_err = exc
                    await asyncio.sleep(full_jitter_backoff(attempt))
                    continue

                choices = data.get("choices") or []
                if not choices:
                    await self._release_budget(reserve_usd)
                    last_err = RuntimeError(f"Empty choices from {model}: {str(data)[:200]}")
                    await asyncio.sleep(full_jitter_backoff(attempt))
                    continue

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
                    self._reserved_cost_usd = max(0.0, self._reserved_cost_usd - reserve_usd)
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

            await self._release_budget(reserve_usd)

            if resp.status_code in (429, 500, 502, 503, 504):
                ra_delay = parse_retry_after(resp.headers.get("Retry-After"), max_delay=60.0)
                delay = ra_delay if ra_delay is not None else full_jitter_backoff(attempt)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                await asyncio.sleep(delay)
                continue

            if resp.status_code == 400 and json_mode and "response_format" in payload:
                payload.pop("response_format", None)
                last_err = RuntimeError(f"HTTP 400 json fallback: {resp.text[:200]}")
                continue

            raise RuntimeError(f"HTTP {resp.status_code} from {model}: {resp.text[:250]}")

        raise RuntimeError(f"Call failed after {self.max_retries} retries: {last_err}")
