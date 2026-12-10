"""Turn a size-tier input into a (min_subs, max_subs) range.

Accepted inputs:
  "small" / "medium" / "large"   -> ranges from config.yaml
  "100K"                         -> 100,000 ± tolerance  (default ±50% -> 50K–150K)
  "1-2M", "100K-500K", "50000-80000" -> explicit range
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

_SUFFIX = {"": 1, "k": 1_000, "m": 1_000_000}
_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([km]?)\s*$")


def _parse_number(token: str, default_suffix: str = "") -> Tuple[int, str]:
    m = _NUM_RE.match(token.lower())
    if not m:
        raise ValueError(f"Can't read subscriber number: '{token}'")
    value, suffix = m.group(1), m.group(2) or default_suffix
    return int(float(value) * _SUFFIX[suffix]), suffix


def parse_tier(
    tier: str, tiers_cfg: dict, tolerance: float = 0.5
) -> Tuple[int, Optional[int]]:
    t = tier.strip().lower()

    # 1) Named tier
    if t in tiers_cfg:
        lo, hi = tiers_cfg[t]
        return int(lo), (int(hi) if hi is not None else None)

    # 2) Explicit range "a-b"
    if "-" in t:
        left, right = [p.strip() for p in t.split("-", 1)]
        hi, right_suffix = _parse_number(right)
        # "1-2M": the left side borrows the right side's suffix
        lo, _ = _parse_number(left, default_suffix=right_suffix if not re.search(r"[km]", left) else "")
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi

    # 3) Single value "100K" -> ± tolerance
    v, _ = _parse_number(t)
    return int(v * (1 - tolerance)), int(v * (1 + tolerance))


def in_range(subs: Optional[int], lo: int, hi: Optional[int]) -> bool:
    if subs is None:  # hidden subscriber count
        return False
    return subs >= lo and (hi is None or subs <= hi)
