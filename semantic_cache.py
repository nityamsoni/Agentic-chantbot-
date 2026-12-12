"""Semantic answer cache: reuse an answer when the user asks (nearly) the same question again.

A question is embedded (local MiniLM, no API call) and compared with earlier cached
questions of the same user. Above a cosine threshold the stored answer is returned
without calling the LLM, which saves tokens, rate limit and seconds.

Caching answers is only safe for stable, self-contained questions, so the policy
is deliberately conservative:

- Scope is per user (and memory on/off): answers can be personalised, never shared.
- Never for live or time-sensitive data (prices, weather, news, "today", "latest"),
  follow-ups that lean on earlier messages, PDF chats, research mode or notes.
- Only answers whose turn used no tools, or only stable ones (calculator, Wikipedia,
  web search / fetch), and that the output guard did not change, are stored.
- A hit also needs the same numbers and the same negation as the cached question,
  since "2+3" vs "2+4" or "is X safe" vs "is X not safe" embed almost identically.
- Entries expire (default 12 hours) and each user keeps a bounded number.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_VOLATILE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|now|current(ly)?|latest|recent(ly)?|this (week|month|year)|live|"
    r"right now|price|prices|stocks?|shares?|ticker|market|crypto|bitcoin|weather|forecast|temperature|"
    r"rain|news|headlines?|score|exchange rate|convert|currency|time in|what time|date|deadline|"
    r"my notes?|notes?|remind\w*|to-?do|remember|forget|my (resume|cv|pdf|document|file)|attached|upload\w*|"
    r"this (pdf|document|file|resume|cv))\b", re.I)
# Words that only make sense with earlier messages ("explain it again", "what about that?").
_FOLLOW_UP = re.compile(
    r"\b(it|its|that|this|these|those|they|them|he|she|his|her|above|previous|earlier|again|more|also|same|"
    r"continue|elaborate|shorter|longer|rewrite|instead|another|else|you said|your answer)\b", re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NEGATION = re.compile(r"\b(not|no|never|without|isn't|aren't|don't|doesn't|can't|cannot|won't|shouldn't)\b|n't\b", re.I)

STABLE_TOOLS = frozenset({"calculator", "wikipedia_lookup", "web_search", "fetch_url"})


@dataclass(frozen=True)
class CacheSettings:
    enabled: bool = True
    threshold: float = 0.93
    ttl_seconds: float = 12 * 3600
    max_per_user: int = 200
    max_users: int = 500
    min_chars: int = 8
    max_chars: int = 500
    max_answer_chars: int = 12000

    @classmethod
    def from_env(cls) -> "CacheSettings":
        return cls(
            enabled=os.getenv("SEMANTIC_CACHE", "on").strip().lower() not in {"0", "off", "false", "no"},
            threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.93")),
            ttl_seconds=float(os.getenv("SEMANTIC_CACHE_TTL_HOURS", "12")) * 3600,
            max_per_user=int(os.getenv("SEMANTIC_CACHE_MAX_PER_USER", "200")),
        )


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def question_eligible(text: str, *, has_history: bool, settings: CacheSettings) -> bool:
    """Is this question stable and self-contained enough to answer from (or store into) cache?"""
    clean = normalise(text)
    if not (settings.min_chars <= len(clean) <= settings.max_chars):
        return False
    if _VOLATILE.search(clean):
        return False
    if has_history and _FOLLOW_UP.search(clean):
        return False
    return True


def _numbers(text: str) -> list[str]:
    return _NUMBER.findall(text or "")


def _negated(text: str) -> bool:
    return bool(_NEGATION.search(text or ""))


class SemanticCache:
    """Thread-safe in-process cache of (question embedding -> answer), partitioned by scope."""

    def __init__(self, embed: Callable[[str], list[float]], settings: Optional[CacheSettings] = None,
                 clock: Callable[[], float] = time.monotonic, background: bool = False) -> None:
        self.settings = settings or CacheSettings.from_env()
        self._embed = embed
        self._clock = clock
        self._background = background
        self._lock = threading.Lock()
        self._scopes: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
        self._vectors: "OrderedDict[str, list[float]]" = OrderedDict()  # small memo of recent embeddings
        self.hits = 0
        self.misses = 0

    def _vector(self, question: str) -> list[float]:
        key = normalise(question)
        with self._lock:
            if key in self._vectors:
                self._vectors.move_to_end(key)
                return self._vectors[key]
        vector = list(self._embed(key))
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        vector = [v / norm for v in vector]
        with self._lock:
            self._vectors[key] = vector
            while len(self._vectors) > 256:
                self._vectors.popitem(last=False)
        return vector

    def _live(self, scope: str) -> list[dict[str, Any]]:
        now = self._clock()
        entries = [e for e in self._scopes.get(scope, []) if e["expires"] > now]
        if entries:
            self._scopes[scope] = entries
            self._scopes.move_to_end(scope)
        else:
            self._scopes.pop(scope, None)
        return entries

    def lookup(self, scope: str, question: str) -> Optional[dict[str, Any]]:
        """Best cached answer for a semantically equivalent question, or None."""
        if not self.settings.enabled or not scope:
            return None
        with self._lock:
            has_entries = bool(self._live(scope))
        if not has_entries:
            self.misses += 1
            return None
        vector = self._vector(question)
        numbers, negated = _numbers(question), _negated(question)
        best, best_score = None, -1.0
        with self._lock:
            for entry in self._live(scope):
                if entry["numbers"] != numbers or entry["negated"] != negated:
                    continue
                score = sum(a * b for a, b in zip(vector, entry["vector"]))
                if score > best_score:
                    best, best_score = entry, score
        if best is None or best_score < self.settings.threshold:
            self.misses += 1
            return None
        self.hits += 1
        best["hits"] += 1
        logger.info("semantic_cache_hit similarity=%.3f", best_score)
        return {"answer": best["answer"], "question": best["question"], "similarity": round(best_score, 3)}

    def store(self, scope: str, question: str, answer: str) -> bool:
        s = self.settings
        if not s.enabled or not scope or not answer.strip() or len(answer) > s.max_answer_chars:
            return False
        vector = self._vector(question)
        entry = {"question": question.strip()[:s.max_chars], "answer": answer, "vector": vector,
                 "numbers": _numbers(question), "negated": _negated(question),
                 "expires": self._clock() + s.ttl_seconds, "hits": 0}
        key = normalise(question)
        with self._lock:
            entries = [e for e in self._live(scope) if normalise(e["question"]) != key]
            entries.append(entry)
            self._scopes[scope] = entries[-s.max_per_user:]
            self._scopes.move_to_end(scope)
            while len(self._scopes) > s.max_users:
                self._scopes.popitem(last=False)
        return True

    def store_soon(self, scope: str, question: str, answer: str) -> None:
        """Store without delaying the caller (embedding can take a moment on first use)."""
        if not self._background:
            self.store(scope, question, answer)
            return

        def run() -> None:
            try:
                self.store(scope, question, answer)
            except Exception as error:  # noqa: BLE001
                logger.warning("semantic_cache_store_failed error_type=%s", type(error).__name__)

        threading.Thread(target=run, name="semantic-cache-store", daemon=True).start()

    def clear(self, scope: Optional[str] = None) -> None:
        with self._lock:
            if scope is None:
                self._scopes.clear()
            else:
                self._scopes.pop(scope, None)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            entries = sum(len(v) for v in self._scopes.values())
        return {"hits": self.hits, "misses": self.misses, "entries": entries}


def cache_scope(configurable: dict[str, Any]) -> str:
    """Per-user partition; memory on/off are separate because answers may be personalised."""
    user = configurable.get("user_id") or configurable.get("thread_owner_id")
    if not user:
        return ""
    return f"{user}|mem={'on' if configurable.get('memory_enabled') is True else 'off'}"


def turn_cacheable(tool_names: list[str]) -> bool:
    return all(name in STABLE_TOOLS for name in tool_names)
