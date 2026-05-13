from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import time

from reliability_lab.cache import ResponseCache, SharedRedisCache
from reliability_lab.circuit_breaker import CircuitBreaker, CircuitOpenError
from reliability_lab.providers import FakeLLMProvider, ProviderError, ProviderResponse


@dataclass(slots=True)
class GatewayResponse:
    text: str
    route: str
    provider: str | None
    cache_hit: bool
    latency_ms: float
    estimated_cost: float
    route_reason: str | None = None
    error: str | None = None


class ReliabilityGateway:
    """Routes requests through cache, circuit breakers, and fallback providers."""

    def __init__(
        self,
        providers: list[FakeLLMProvider],
        breakers: dict[str, CircuitBreaker],
        cache: ResponseCache | SharedRedisCache | None = None,
        cost_budget: float | None = None,
    ):
        self.providers = providers
        self.breakers = breakers
        self.cache = cache
        self.cost_budget = cost_budget
        self.cumulative_estimated_cost = 0.0

    def complete(self, prompt: str) -> GatewayResponse:
        """Return a reliable response or a static fallback."""
        started_at = time.perf_counter()
        cached, score = self._safe_cache_get(prompt)
        if cached is not None:
            return GatewayResponse(
                text=cached,
                route="cache_hit",
                provider=None,
                cache_hit=True,
                latency_ms=self._elapsed_ms(started_at),
                estimated_cost=0.0,
                route_reason=f"semantic_cache_match:{score:.2f}",
            )

        last_error: str | None = None
        route_reasons: list[str] = []

        for index, provider in enumerate(self.providers):
            breaker = self.breakers.get(provider.name)
            if breaker is None:
                last_error = f"{provider.name}: missing circuit breaker"
                route_reasons.append(last_error)
                continue

            if self._should_skip_provider(provider, prompt, index):
                remaining = max(0.0, (self.cost_budget or 0.0) - self.cumulative_estimated_cost)
                last_error = f"{provider.name}: skipped due to cost budget (remaining={remaining:.6f})"
                route_reasons.append(last_error)
                continue

            try:
                response: ProviderResponse = breaker.call(provider.complete, prompt)
            except CircuitOpenError as exc:
                last_error = f"{provider.name}: {exc}"
                route_reasons.append(last_error)
                continue
            except ProviderError as exc:
                last_error = f"{provider.name}: {exc}"
                route_reasons.append(last_error)
                continue
            except Exception as exc:
                last_error = f"{provider.name}: unexpected error: {exc}"
                route_reasons.append(last_error)
                continue

            self.cumulative_estimated_cost += response.estimated_cost
            self._safe_cache_set(prompt, response.text, {"provider": provider.name})

            route = "primary" if index == 0 else "fallback"
            route_reason = "served_by_primary_provider" if index == 0 else f"served_by_fallback_after:{len(route_reasons)}"
            return GatewayResponse(
                text=response.text,
                route=route,
                provider=provider.name,
                cache_hit=False,
                latency_ms=self._elapsed_ms(started_at),
                estimated_cost=response.estimated_cost,
                route_reason=route_reason,
                error="; ".join(route_reasons) if route_reasons else None,
            )

        return GatewayResponse(
            text="The service is temporarily degraded. Please try again soon.",
            route="static_fallback",
            provider=None,
            cache_hit=False,
            latency_ms=self._elapsed_ms(started_at),
            estimated_cost=0.0,
            route_reason="all_providers_unavailable",
            error="; ".join(route_reasons) if route_reasons else last_error or "no providers configured",
        )

    def _safe_cache_get(self, prompt: str) -> tuple[str | None, float]:
        if self.cache is None:
            return None, 0.0

        try:
            cached, score = self.cache.get(prompt)
        except Exception:
            return None, 0.0

        if cached is None or not isinstance(cached, str) or not cached.strip():
            return None, 0.0
        if not isinstance(score, (int, float)) or not isfinite(score):
            return None, 0.0
        return cached, float(score)

    def _safe_cache_set(self, prompt: str, response_text: str, metadata: dict[str, str]) -> None:
        if self.cache is None or not response_text.strip():
            return

        try:
            self.cache.set(prompt, response_text, metadata)
        except Exception:
            return

    def _should_skip_provider(self, provider: FakeLLMProvider, prompt: str, index: int) -> bool:
        if self.cost_budget is None:
            return False

        projected_cost = self.cumulative_estimated_cost + self._estimate_request_cost(provider, prompt)
        if projected_cost <= self.cost_budget:
            return False

        remaining_providers = self.providers[index + 1 :]
        return any(candidate.cost_per_1k_tokens <= provider.cost_per_1k_tokens for candidate in remaining_providers)

    @staticmethod
    def _estimate_request_cost(provider: FakeLLMProvider, prompt: str) -> float:
        prompt_tokens = max(1, len(prompt.split()))
        expected_output_tokens = 50
        return (prompt_tokens + expected_output_tokens) / 1000.0 * provider.cost_per_1k_tokens

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return (time.perf_counter() - started_at) * 1000.0
