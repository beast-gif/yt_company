"""Small LLM client for any OpenAI-compatible API (Velona by default).

chat_json() sends a system + user prompt and returns the reply parsed as a dict.
It does not depend on the provider supporting response_format=json; it asks
for JSON in the prompt and extracts the first {...} block from the reply.
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Optional

from openai import OpenAI

class LLMOutOfBalance(BaseException):
    """LLM provider says the account has no balance (HTTP 402).
    BaseException on purpose: it passes through the many 'except Exception' blocks
    and stops the run, instead of every later call failing one by one."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _extract_json(text: str) -> dict:
    text = _FENCE_RE.sub("", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model reply")
    return json.loads(text[start : end + 1])


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        temperature: float = 0.1,
        max_retries: int = 3,
        timeout_s: float = 60,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
        self.temperature = temperature
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def chat_json(self, model: str, system: str, user: str, max_tokens: int = 1200) -> dict:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                usage = getattr(resp, "usage", None)
                with self._lock:
                    self.calls += 1
                    if usage:
                        self.prompt_tokens += usage.prompt_tokens or 0
                        self.completion_tokens += usage.completion_tokens or 0
                return _extract_json(resp.choices[0].message.content or "")
            except Exception as e:  # network error, rate limit, bad JSON...
                msg = str(e)
                if "402" in msg or "Balance" in msg or "insufficient" in msg.lower():
                    raise LLMOutOfBalance(f"LLM provider is out of balance: {msg[:200]}")
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)  # 2s, 4s, ...
        raise RuntimeError(f"LLM call failed after {self.max_retries} tries: {last_err}")