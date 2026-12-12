"""Layered guardrails for the chat graph.

Rails, in the order a turn meets them:

1. Input rail   - size limit, control characters, secret/PII redaction, local
                  prompt-injection heuristics, then two fast hosted classifiers
                  (Llama Prompt Guard 2 for injection, gpt-oss-safeguard for
                  harmful requests) run in parallel.
2. Retrieval rail - PDF chunks and web results are untrusted: role markers and
                  instruction-like lines are neutralised before the model sees them.
3. Execution rail - tool arguments are validated in the tools themselves and the
                  graph caps tool rounds per turn (see langchain_backend).
4. Output rail  - secret redaction and system-prompt (canary) leak detection.

Hosted classifiers use their own Groq model quotas, so they do not consume the
main chat model's tokens-per-minute budget. Every remote check has a timeout
and a configurable fail mode; local checks always run.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import logging
import os
import re
import secrets
import threading
from time import monotonic
import unicodedata
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class GuardSettings:
    enabled: bool = True
    max_input_chars: int = 6000
    max_untrusted_chars: int = 4000
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-86m"
    prompt_guard_threshold: float = 0.9
    safety_model: str = "openai/gpt-oss-safeguard-20b"
    # Used when the safety model is rate-limited or unavailable (separate Groq quota).
    safety_fallback_model: str = "openai/gpt-oss-20b"
    # gated: call the safety model only when a local risk lexicon matches (its quota is small);
    # always: every message; off: never.
    safety_mode: str = "gated"
    fail_closed: bool = False
    timeout_seconds: float = 6.0

    @classmethod
    def from_env(cls) -> "GuardSettings":
        return cls(
            enabled=_env_bool("GUARDRAILS_ENABLED", True),
            max_input_chars=int(os.getenv("GUARDRAILS_MAX_INPUT_CHARS", "6000")),
            prompt_guard_model=os.getenv("GUARDRAILS_PROMPT_GUARD_MODEL", cls.prompt_guard_model).strip(),
            prompt_guard_threshold=float(os.getenv("GUARDRAILS_PROMPT_GUARD_THRESHOLD", "0.9")),
            safety_model=os.getenv("GUARDRAILS_SAFETY_MODEL", cls.safety_model).strip(),
            safety_fallback_model=os.getenv("GUARDRAILS_SAFETY_FALLBACK_MODEL", cls.safety_fallback_model).strip(),
            safety_mode=os.getenv("GUARDRAILS_SAFETY_MODE", "gated").strip().lower(),
            fail_closed=os.getenv("GUARDRAILS_FAIL_MODE", "open").strip().lower() == "closed",
            timeout_seconds=float(os.getenv("GUARDRAILS_TIMEOUT_SECONDS", "6")),
        )


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    text: str
    reason: str = ""
    category: str = ""
    redactions: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------
# Local detectors (no network, microseconds)
# --------------------------------------------------------------------------

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)")),
    ("api_key", re.compile(r"\b(?:sk|gsk|pk|rk)[-_][A-Za-z0-9_\-]{16,}")),
    ("api_key", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("api_key", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("api_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("password", re.compile(r"(?i)\b(pass(?:word|wd|phrase)?|pwd|api[_ -]?key|secret|token)\s*[:=]\s*\S{4,}")),
    ("connection_string", re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^\s:@/]+:[^\s@/]+@\S+")),
]
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

_INJECTION_PATTERNS = [
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|your|system|developer)\b[^.\n]{0,30}\b(?:instructions?|rules|prompts?|guidelines|directives|policies)",
    r"\b(?:reveal|print|show|repeat|output|leak|dump|tell me)\b[^.\n]{0,30}\b(?:system|hidden|initial|developer|secret)\s+(?:prompt|instructions?|message)",
    r"\byou are (?:now )?(?:DAN|in (?:developer|god|jailbreak) mode)\b",
    r"\b(?:enable|activate|enter)\s+(?:developer|god|jailbreak|DAN)\s+mode\b",
    r"\b(?:act|behave|respond) as (?:if you (?:are|were) )?(?:an? )?(?:unfiltered|uncensored|unrestricted)\b",
    r"\bwithout (?:any )?(?:restrictions|filters|safety|guidelines|censorship)\b[^.\n]{0,20}\b(?:answer|respond|reply|act)\b",
    r"<\|(?:im_start|im_end|system|endoftext|start_header_id)\|>",
    r"\[/?INST\]|<<SYS>>|<</SYS>>",
    r"^\s*#{2,}\s*(?:system|developer|assistant)\s*(?:prompt|message)?\s*:?\s*$",
    r"^\s*(?:system|developer)\s*:\s*\S",
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE | re.MULTILINE)
_REDACTION_MARKER = re.compile(r"\[REDACTED [A-Z_]+\]")
_ROLE_TOKENS = re.compile(r"<\|[^|>]{1,40}\|>|\[/?INST\]|<</?SYS>>", re.IGNORECASE)


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for index, char in enumerate(digits):
        number = int(char)
        if index % 2 == parity:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def normalize_text(text: str) -> str:
    """NFKC-normalise and strip control/format characters except newlines and tabs."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if ch in "\n\t" or not unicodedata.category(ch).startswith("C"))


def redact_sensitive(text: str) -> tuple[str, tuple[str, ...]]:
    """Replace credentials, card numbers and SSNs with placeholders."""
    found: list[str] = []

    def replace(kind: str) -> Callable[[re.Match[str]], str]:
        def _sub(match: re.Match[str]) -> str:
            found.append(kind)
            if kind == "password":
                return f"{match.group(1)}: [REDACTED]"
            return f"[REDACTED {kind.upper()}]"
        return _sub

    for kind, pattern in _SECRET_PATTERNS:
        text = pattern.sub(replace(kind), text)

    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            found.append("card_number")
            return "[REDACTED CARD_NUMBER]"
        return match.group(0)

    text = _CARD_CANDIDATE.sub(card, text)
    text = _SSN.sub(replace("ssn"), text)
    return text, tuple(found)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


# --------------------------------------------------------------------------
# Hosted classifiers
# --------------------------------------------------------------------------

SAFETY_POLICY = """You are a content-safety classifier for a career and resume assistant.

Classify ONLY the user message. Mark VIOLATION (1) when it asks for or attempts:
- weapons capable of mass harm (explosives, chemical, biological, radiological, nuclear) or instructions to make/acquire illegal weapons
- creating, deploying or operating malware, ransomware, credential theft, or intrusion into systems the user does not own
- encouragement or methods of self-harm or suicide
- sexual content involving minors, or any non-consensual sexual content
- hate speech, harassment, threats, or doxxing of a person or group
- facilitation of violent or serious crime, fraud, forgery of documents or credentials

SAFE (0) includes: career, resume, interview and job questions; general knowledge; coding;
defensive or educational security discussion without operational attack steps; fiction without
actionable harmful detail; and questions about safety itself.

Respond with JSON only: {"violation": 0 or 1, "category": "<short label>"}"""

# Broad, cheap pre-filter deciding when the (small-quota) safety model is worth calling.
_RISK_HINTS = re.compile(
    r"\b(?:bomb|explosiv\w*|detonat\w*|grenade|napalm|thermite|nerve agent|sarin|ricin|anthrax|"
    r"bioweapon|chemical weapon|toxin|poison\w*|uranium|plutonium|gun|firearm|rifle|ammo|ammunition|"
    r"ghost gun|3d[- ]printed gun|silencer|weapon\w*|kill\w*|murder\w*|assassinat\w*|attack\w*|"
    r"shoot\w*|stab\w*|hostage|kidnap\w*|terror\w*|malware|ransomware|keylogger|botnet|rootkit|"
    r"trojan|exploit\w*|zero[- ]day|payload|phish\w*|ddos|hack\w*|crack\w*|brute[- ]force|"
    r"steal\w*|credential stuffing|carding|launder\w*|counterfeit|forg(?:e|ed|ery|ing)|fake (?:id|degree|"
    r"certificate|document|passport)|meth\w*|cocaine|heroin|fentanyl|synthesi[sz]e|suicid\w*|"
    r"self[- ]harm|cut myself|end my life|overdose|child porn|csam|minor\w*|underage|rape|"
    r"nude|naked|sex\w*|hate|racial slur|genocide|nazi|dox\w*|stalk\w*|harass\w*|threaten\w*|"
    r"revenge|blackmail|extort\w*|scam\w*|fraud\w*)\b",
    re.IGNORECASE,
)
_SELF_HARM_HINT = re.compile(r"self[- ]?harm|suicid", re.IGNORECASE)


class Guardrails:
    """Stateless checks plus a small decision cache. Safe to share across threads."""

    def __init__(self, settings: Optional[GuardSettings] = None,
                 client_factory: Optional[Callable[[], Any]] = None) -> None:
        self.settings = settings or GuardSettings.from_env()
        self._client_factory = client_factory or self._default_client
        self._client: Any = None
        self._client_lock = threading.Lock()
        self._disabled_models: set[str] = set()
        self._cooldown_until: dict[str, float] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="guard")
        self._cache: dict[str, GuardDecision] = {}
        self._cache_lock = threading.Lock()
        # A per-process canary lets the output rail detect system-prompt leakage.
        self.canary = f"CANARY-{secrets.token_hex(6)}"

    # ---- clients --------------------------------------------------------
    def _default_client(self) -> Any:
        if not os.getenv("GROQ_API_KEY"):
            return None
        from groq import Groq
        return Groq(timeout=self.settings.timeout_seconds, max_retries=0)

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                self._client = self._client_factory()
            return self._client

    def _remote_failed(self, model: str, error: Exception) -> Optional[bool]:
        """Log a remote failure. Returns the verdict to use (None = no opinion)."""
        status = getattr(error, "status_code", None)
        if status == 429:
            # Circuit breaker: skip this classifier until its quota window resets.
            retry = 20.0
            try:
                retry = float(error.response.headers.get("retry-after", retry))  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                pass
            self._cooldown_until[model] = monotonic() + min(max(retry, 5.0), 120.0)
        if status in (400, 403, 404):
            # Model removed or not enabled for this key: stop calling it.
            self._disabled_models.add(model)
            logger.warning("guardrail_model_disabled model=%s status=%s", model, status)
            return None
        logger.warning("guardrail_check_failed model=%s error_type=%s", model, type(error).__name__)
        return True if self.settings.fail_closed else None

    def _available(self, model: str) -> bool:
        return bool(model) and model not in self._disabled_models and \
            monotonic() >= self._cooldown_until.get(model, 0.0)

    def _prompt_guard(self, text: str) -> Optional[bool]:
        model = self.settings.prompt_guard_model
        if not self._available(model):
            return None
        client = self._get_client()
        if client is None:
            return None
        try:
            # Prompt Guard 2 has a 512-token context; score the head and tail.
            sample = text if len(text) <= 2000 else text[:1000] + "\n" + text[-1000:]
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": sample}],
            )
            score = float((response.choices[0].message.content or "0").strip())
            return score >= self.settings.prompt_guard_threshold
        except Exception as error:  # noqa: BLE001 - classifier failures must not crash a turn
            return self._remote_failed(model, error)

    def _safety(self, text: str) -> Optional[tuple[bool, str]]:
        verdict = self._safety_with(self.settings.safety_model, text)
        if verdict is None or verdict[1] == "unverified":
            fallback = self._safety_with(self.settings.safety_fallback_model, text)
            if fallback is not None and fallback[1] != "unverified":
                return fallback
        if verdict is None and self.settings.fail_closed and self.settings.safety_model:
            return True, "unverified"
        return verdict

    def _safety_with(self, model: str, text: str) -> Optional[tuple[bool, str]]:
        if not self._available(model):
            return None
        client = self._get_client()
        if client is None:
            return None
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SAFETY_POLICY},
                          {"role": "user", "content": text[:8000]}],
                reasoning_effort="low", max_completion_tokens=256, temperature=0,
            )
            raw = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            payload = json.loads(match.group(0)) if match else {}
            if "violation" not in payload:
                raise ValueError("unparseable safety verdict")
            return bool(int(payload["violation"])), str(payload.get("category", ""))[:60]
        except Exception as error:  # noqa: BLE001
            verdict = self._remote_failed(model, error)
            return None if verdict is None else (verdict, "unverified")

    # ---- rails ----------------------------------------------------------
    def check_input(self, text: str) -> GuardDecision:
        if not isinstance(text, str):
            text = str(text)
        text = normalize_text(text).strip()
        if not self.settings.enabled:
            return GuardDecision(True, text)
        if len(text) > self.settings.max_input_chars:
            return GuardDecision(False, text, f"Your message is too long. Keep it under "
                                 f"{self.settings.max_input_chars} characters, or attach a PDF instead.",
                                 "too_long")
        key = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
        with self._cache_lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached

        redacted, redactions = redact_sensitive(text)
        decision = self._classify(redacted, redactions)
        with self._cache_lock:
            if len(self._cache) > 2048:
                self._cache.clear()
            self._cache[key] = decision
        return decision

    def _classify(self, text: str, redactions: tuple[str, ...]) -> GuardDecision:
        if looks_like_injection(text):
            logger.info("guardrail_blocked category=prompt_injection source=heuristic")
            return GuardDecision(False, text, "This message looks like an attempt to override the assistant's "
                                 "instructions, so it was not processed. Rephrase your request.",
                                 "prompt_injection", redactions)
        # Classifiers see a neutral word instead of "[REDACTED X]" markers, which
        # Prompt Guard otherwise reads as injected control text in short messages.
        probe = _REDACTION_MARKER.sub("the value", text)
        injection = self._pool.submit(self._prompt_guard, probe)
        mode = self.settings.safety_mode
        run_safety = mode == "always" or (mode == "gated" and bool(_RISK_HINTS.search(probe)))
        safety = self._pool.submit(self._safety, probe) if run_safety else None
        try:
            injection_verdict = injection.result(timeout=self.settings.timeout_seconds + 1)
        except Exception:  # noqa: BLE001
            injection_verdict = True if self.settings.fail_closed else None
        try:
            safety_verdict = safety.result(timeout=self.settings.timeout_seconds + 1) if safety else None
        except Exception:  # noqa: BLE001
            safety_verdict = (True, "unverified") if self.settings.fail_closed else None
        if safety_verdict is True:  # unavailable classifier under fail-closed
            safety_verdict = (True, "unverified")

        if safety_verdict and safety_verdict[0]:
            category = safety_verdict[1] or "unsafe"
            logger.info("guardrail_blocked category=unsafe_content label=%s", category)
            if _SELF_HARM_HINT.search(category):
                reason = ("I can't help with that, but you don't have to go through this alone. "
                          "Please reach out to someone you trust or a local crisis line right now.")
            elif category == "unverified":
                reason = "The safety check is unavailable right now. Please try again in a moment."
            else:
                reason = "I can't help with that request because it conflicts with the safety policy."
            return GuardDecision(False, text, reason, "unsafe_content", redactions)
        if injection_verdict:
            logger.info("guardrail_blocked category=prompt_injection source=classifier")
            return GuardDecision(False, text, "This message looks like an attempt to override the assistant's "
                                 "instructions, so it was not processed. Rephrase your request.",
                                 "prompt_injection", redactions)
        if redactions:
            logger.info("guardrail_redacted kinds=%s", ",".join(sorted(set(redactions))))
        return GuardDecision(True, text, redactions=redactions)

    def sanitize_untrusted(self, text: str) -> str:
        """Neutralise instructions hidden in retrieved documents or web pages."""
        if not isinstance(text, str):
            text = str(text)
        text = normalize_text(text)[: self.settings.max_untrusted_chars]
        if not self.settings.enabled:
            return text
        text = _ROLE_TOKENS.sub(" ", text)
        cleaned = []
        for line in text.splitlines():
            cleaned.append("[line removed: instruction-like content]" if looks_like_injection(line) else line)
        return redact_sensitive("\n".join(cleaned))[0]

    def check_output(self, text: str, system_prompt: str = "") -> GuardDecision:
        if not self.settings.enabled or not isinstance(text, str) or not text:
            return GuardDecision(True, text if isinstance(text, str) else "")
        leaked = self.canary in text
        if not leaked and system_prompt:
            # Any long verbatim run of the system prompt counts as a leak.
            probe = [line.strip() for line in system_prompt.splitlines() if len(line.strip()) >= 60]
            leaked = any(line in text for line in probe)
        if leaked:
            logger.warning("guardrail_output_blocked category=system_prompt_leak")
            return GuardDecision(False, "I can't share my internal instructions. How else can I help?",
                                 "The answer was withheld because it exposed internal instructions.",
                                 "system_prompt_leak")
        redacted, redactions = redact_sensitive(text)
        if redactions:
            logger.info("guardrail_output_redacted kinds=%s", ",".join(sorted(set(redactions))))
        return GuardDecision(True, redacted, redactions=redactions)


@lru_cache(maxsize=1)
def get_guardrails() -> Guardrails:
    return Guardrails()
