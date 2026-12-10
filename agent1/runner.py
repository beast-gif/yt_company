"""Run a script's main() and turn 'out of balance / credits' into a clear one-line stop."""
from __future__ import annotations

import sys

from agent1.llm import LLMOutOfBalance
from agent2.firecrawl_client import FirecrawlOutOfCredits


def run(main) -> None:
    try:
        main()
    except LLMOutOfBalance as e:
        sys.exit(f"\nSTOPPED: {e}\nTop up the LLM balance, then re-run (finished work is cached).")
    except FirecrawlOutOfCredits as e:
        sys.exit(f"\nSTOPPED: {e}\nWait for the monthly refresh or upgrade the plan, then re-run.")