"""Pick the model tier for a turn: "fast" (gpt-oss-20b) or "smart" (gpt-oss-120b).

Local heuristics, no extra LLM call: the router costs zero tokens and ~0 ms. Simple
lookups and small talk go to the fast model (cheaper, quicker, its own Groq quota);
reasoning, writing, code, document work and long or multi-part requests go to the
smart model. Both directions fall back to the other model on failure (see backend).
"""

from __future__ import annotations

import os
import re
from typing import Literal

Tier = Literal["fast", "smart"]

_SMART_WORDS = re.compile(
    r"\b(why|how (do|does|can|should|would)|explain|analy[sz]\w*|compare|comparison|evaluat\w*|assess|plan|"
    r"strategy|strateg\w*|design|architect\w*|pros and cons|trade-?offs?|step by step|essay|article|report|"
    r"write|draft|rewrite|improve|optimi[sz]\w*|recommend\w*|should i|prove|derive|summari[sz]\w*|translate|"
    r"critique|review|brainstorm|outline|cover letter|interview|debug|refactor|implement|algorithm|"
    r"code|function|class|regex|sql|python|javascript|error|exception|traceback|bug)\b", re.I)
_DOC_WORDS = re.compile(r"\b(resume|cv|document|pdf|attached|my (experience|skills|projects|profile)|"
                        r"this file|the file|page \d+)\b", re.I)
_CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+[:(]|Traceback \(most recent call last\)|;\s*$", re.M)


def routing_enabled() -> bool:
    return os.getenv("MODEL_ROUTING", "on").strip().lower() not in {"0", "off", "false", "no"}


def classify(text: str, *, has_document: bool = False, has_data: bool = False) -> Tier:
    """Return "smart" when the message needs reasoning, writing, code or document work."""
    text = (text or "").strip()
    if not text:
        return "fast"
    if len(text) > 280 or text.count("?") >= 2 or text.count("\n") >= 3:
        return "smart"
    if _CODE.search(text) or _SMART_WORDS.search(text):
        return "smart"
    if has_data and len(text) > 12:
        return "smart"  # data questions mean writing pandas code: the 120b model is far more reliable
    if has_document and _DOC_WORDS.search(text):
        return "smart"
    return "fast"


def choose_tier(text: str, *, has_document: bool = False, has_data: bool = False, mode: str = "auto") -> Tier:
    """Apply the user's override (fast / smart) or classify automatically."""
    mode = (mode or "auto").strip().lower()
    if mode in {"fast", "smart"}:
        return mode  # type: ignore[return-value]
    if not routing_enabled():
        return "smart"
    return classify(text, has_document=has_document, has_data=has_data)
