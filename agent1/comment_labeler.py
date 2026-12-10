"""Step 4a — Label YouTube comments for audience signals (batched LLM calls).

Each comment gets: language, life_stage, purchase_intent, sentiment, interests, region_hint.
Only the LABELS come from the LLM; all counting happens in aggregator.py.
"""
from __future__ import annotations

from typing import List, Optional

from .llm import LLMClient

LANGUAGES = [
    "Telugu", "Telugu-English", "Hindi", "Hindi-English", "Tamil", "Tamil-English",
    "Kannada", "Malayalam", "English", "Other",
]
LIFE_STAGES = ["student", "working_professional", "parent", "homemaker", "business_owner", "creator", "unknown"]
SENTIMENTS = ["positive", "neutral", "negative"]

SYSTEM_PROMPT = """You label YouTube comments for audience research.
Comments may be in Telugu, Hindi, Tamil, Kannada or Malayalam script, romanized
(e.g. 'bagundi anna', 'bhai kaunsa lu'), or mixed with English.
Be conservative: only mark a life stage or region when the comment gives a real cue.
Answer ONLY with one JSON object, no extra text."""

USER_TEMPLATE = """Label each numbered comment.

Definitions:
- language: one of {languages} (romanized Telugu counts as Telugu-English)
- life_stage: one of {life_stages}. Use a value other than "unknown" ONLY with a clear cue
  (student: college, exams, hostel, semester; parent: my kid/son/daughter; working_professional:
  office, salary, job; homemaker: my kitchen, home use as a housewife; business_owner: my shop/business)
- purchase_intent: true if the commenter asks which to buy, asks price/link/where to buy,
  says they will buy, or says they bought it
- sentiment: one of {sentiments} (toward the video/creator)
- interests: up to 3 short topics the commenter shows interest in (e.g. "gaming", "camera phones"); [] if none
- region_hint: city or state if mentioned or clearly implied, else null

Comments:
{numbered}

Return exactly:
{{"labels": [{{"i": 0, "language": "...", "life_stage": "...", "purchase_intent": false,
  "sentiment": "...", "interests": [], "region_hint": null}}, ...]}}
with exactly {n} items, one per comment, in the same order."""


def _default_label(missing: bool = True) -> dict:
    return {
        "language": "Other", "life_stage": "unknown", "purchase_intent": False,
        "sentiment": "neutral", "interests": [], "region_hint": None, "missing": missing,
    }


def _clean(label: Optional[dict]) -> dict:
    if not isinstance(label, dict):
        return _default_label()
    out = _default_label(missing=False)
    if label.get("language") in LANGUAGES:
        out["language"] = label["language"]
    if label.get("life_stage") in LIFE_STAGES:
        out["life_stage"] = label["life_stage"]
    out["purchase_intent"] = bool(label.get("purchase_intent", False))
    if label.get("sentiment") in SENTIMENTS:
        out["sentiment"] = label["sentiment"]
    if isinstance(label.get("interests"), list):
        out["interests"] = [str(x).strip().lower() for x in label["interests"][:3] if str(x).strip()]
    rh = label.get("region_hint")
    out["region_hint"] = str(rh).strip() if rh and str(rh).strip().lower() not in ("null", "none") else None
    return out


def label_batch(llm: LLMClient, model: str, comments: List[str]) -> List[dict]:
    numbered = "\n".join(f"{i}. {c[:400].replace(chr(10), ' ')}" for i, c in enumerate(comments))
    user = USER_TEMPLATE.format(
        languages=LANGUAGES, life_stages=LIFE_STAGES, sentiments=SENTIMENTS,
        numbered=numbered, n=len(comments),
    )
    result = llm.chat_json(model=model, system=SYSTEM_PROMPT, user=user, max_tokens=3500)
    by_i = {}
    for item in result.get("labels", []) or []:
        if isinstance(item, dict) and isinstance(item.get("i"), int):
            by_i[item["i"]] = item
    return [_clean(by_i.get(i)) for i in range(len(comments))]