from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Shared utilities - use these in both ResponseCache and SharedRedisCache
# ---------------------------------------------------------------------------

PRIVACY_PATTERNS = re.compile(
    r"\b(balance|password|credit.card|ssn|social.security|user.\d+|account.\d+)\b",
    re.IGNORECASE,
)
TOKEN_PATTERN = re.compile(r"\b\w+\b")


def _is_uncacheable(query: str) -> bool:
    """Return True if query contains privacy-sensitive keywords."""
    return bool(PRIVACY_PATTERNS.search(query))


def _looks_like_false_hit(query: str, cached_key: str) -> bool:
    """Return True if query and cached key contain different 4-digit numbers (years, IDs)."""
    nums_q = set(re.findall(r"\b\d{4}\b", query))
    nums_c = set(re.findall(r"\b\d{4}\b", cached_key))
    return bool(nums_q and nums_c and nums_q != nums_c)


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _char_ngrams(text: str, size: int = 3) -> set[str]:
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if not normalized:
        return set()
    if len(normalized) < size:
        return {normalized}
    return {normalized[i : i + size] for i in range(len(normalized) - size + 1)}


def _metadata_marks_uncacheable(metadata: dict[str, str] | None) -> bool:
    if not metadata:
        return False
    risk = metadata.get("expected_risk", "").strip().lower()
    return risk in {"privacy", "financial", "sensitive"}


# ---------------------------------------------------------------------------
# In-memory cache (existing)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CacheEntry:
    key: str
    value: str
    created_at: float
    metadata: dict[str, str]


class ResponseCache:
    """Simple in-memory cache with TTL, semantic matching, and false-hit guardrails."""

    def __init__(self, ttl_seconds: int, similarity_threshold: float):
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.false_hit_log: list[dict[str, object]] = []
        self._entries: list[CacheEntry] = []

    def get(self, query: str) -> tuple[str | None, float]:
        if _is_uncacheable(query):
            return None, 0.0

        best_entry: CacheEntry | None = None
        best_score = 0.0
        now = time.time()
        self._entries = [e for e in self._entries if now - e.created_at <= self.ttl_seconds]

        for entry in self._entries:
            score = self.similarity(query, entry.key)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and _looks_like_false_hit(query, best_entry.key):
            self.false_hit_log.append({"query": query, "cached_key": best_entry.key, "score": best_score})
            return None, best_score

        if best_entry is None or best_score < self.similarity_threshold:
            return None, best_score

        return best_entry.value, best_score

    def set(self, query: str, value: str, metadata: dict[str, str] | None = None) -> None:
        if _is_uncacheable(query) or _metadata_marks_uncacheable(metadata):
            return
        self._entries.append(CacheEntry(query, value, time.time(), metadata or {}))

    @staticmethod
    def similarity(a: str, b: str) -> float:
        """Deterministic similarity with exact-match fast path and year-aware penalties."""
        left_text = a.strip().lower()
        right_text = b.strip().lower()
        if not left_text or not right_text:
            return 0.0
        if left_text == right_text:
            return 1.0

        left_tokens = set(_tokenize(left_text))
        right_tokens = set(_tokenize(right_text))
        if not left_tokens or not right_tokens:
            return 0.0

        token_overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
        left_ngrams = _char_ngrams(left_text)
        right_ngrams = _char_ngrams(right_text)
        if not left_ngrams or not right_ngrams:
            char_overlap = 0.0
        else:
            char_overlap = len(left_ngrams & right_ngrams) / len(left_ngrams | right_ngrams)

        score = (token_overlap * 0.7) + (char_overlap * 0.3)
        if _looks_like_false_hit(a, b):
            score *= 0.2
        return score


# ---------------------------------------------------------------------------
# Redis shared cache (new)
# ---------------------------------------------------------------------------


class SharedRedisCache:
    """Redis-backed shared cache for multi-instance deployments."""

    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int,
        similarity_threshold: float,
        prefix: str = "rl:cache:",
    ):
        import redis as redis_lib

        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.prefix = prefix
        self.false_hit_log: list[dict[str, object]] = []
        self._redis: Any = redis_lib.Redis.from_url(redis_url, decode_responses=True)

    def ping(self) -> bool:
        """Check Redis connectivity."""
        try:
            return bool(self._redis.ping())
        except Exception:
            return False

    def get(self, query: str) -> tuple[str | None, float]:
        """Look up a cached response from Redis."""
        if _is_uncacheable(query):
            return None, 0.0

        exact_key = f"{self.prefix}{self._query_hash(query)}"
        try:
            exact_response = self._redis.hget(exact_key, "response")
            if exact_response is not None:
                return str(exact_response), 1.0

            best_query: str | None = None
            best_response: str | None = None
            best_score = 0.0
            for key in self._redis.scan_iter(f"{self.prefix}*"):
                cached_query = self._redis.hget(key, "query")
                if not cached_query:
                    continue
                score = ResponseCache.similarity(query, str(cached_query))
                if score > best_score:
                    best_score = score
                    best_query = str(cached_query)
                    best_response = self._redis.hget(key, "response")
        except Exception:
            return None, 0.0

        if best_query is not None and _looks_like_false_hit(query, best_query):
            self.false_hit_log.append({"query": query, "cached_key": best_query, "score": best_score})
            return None, best_score

        if best_query is None or best_response is None or best_score < self.similarity_threshold:
            return None, best_score

        return str(best_response), best_score

    def set(self, query: str, value: str, metadata: dict[str, str] | None = None) -> None:
        """Store a response in Redis with TTL."""
        if _is_uncacheable(query) or _metadata_marks_uncacheable(metadata):
            return

        key = f"{self.prefix}{self._query_hash(query)}"
        try:
            self._redis.hset(key, mapping={"query": query, "response": value})
            self._redis.expire(key, self.ttl_seconds)
        except Exception:
            return

    def flush(self) -> None:
        """Remove all entries with this cache prefix (for testing)."""
        for key in self._redis.scan_iter(f"{self.prefix}*"):
            self._redis.delete(key)

    def close(self) -> None:
        """Close Redis connection."""
        if self._redis is not None:
            self._redis.close()

    @staticmethod
    def _query_hash(query: str) -> str:
        """Deterministic short hash for a query string."""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()[:12]
