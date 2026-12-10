"""Step 6d — Research one company: website -> map -> scrape -> news search -> emails -> LLM fields -> P.

Company research does not depend on the creator, so results are cached per company and reused.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List

from agent1.llm import LLMClient
from .email_extractor import extract_contacts
from .firecrawl_client import FirecrawlClient, FirecrawlError
from .page_picker import pick_pages
from .website_finder import find_website

PROMO_TYPES = [
    "sponsors_creators", "creator_program", "affiliate_program", "influencer_marketing",
    "hiring_influencer_marketing", "hiring_marketing", "funding", "product_launch", "expansion",
]
STRONG = {"sponsors_creators", "creator_program", "affiliate_program", "influencer_marketing"}
MEDIUM = {"hiring_influencer_marketing", "hiring_marketing", "funding", "product_launch", "expansion"}
# URL words that clearly mean a creator/affiliate page ('partner' and 'sponsor' are NOT here:
# they are often dealer/distributor or event pages; the LLM judges those from the page text)
CREATOR_URL_WORDS = ["creator", "influencer", "affiliate", "ambassador", "collab"]
# Text that means the site is not a real, running business site yet
PLACEHOLDER_PHRASES = ["launching soon", "coming soon", "under construction", "domain for sale",
                       "this domain is for sale", "buy this domain", "website is under maintenance",
                       "site is under maintenance", "parked domain"]
# Step 5 sources that directly show the company paying creators
DIRECT_SPONSOR_SOURCES = {"youtube_sponsor", "youtuber_past_sponsor"}

SYSTEM_PROMPT = """You research a company for an influencer-marketing team, using ONLY the
website pages and search snippets given. Do not invent facts; use null when unknown.
Answer ONLY with one JSON object, in English."""

USER_TEMPLATE = """COMPANY: {name}
Website: {domain}
Already known from discovery: {known}

WEBSITE PAGES:
{pages}

SEARCH SNIPPETS (employees, funding, news):
{news}

SIZE RULES (priority when they disagree: employees > funding > recognition):
  small  = under ~50 employees, bootstrapped or seed stage, little-known
  medium = ~50-500 employees, Series A-C, known within its category
  big    = 500+ employees, listed or late-stage, or a household / major global brand
Size is for the company as a whole (a sub-brand of a big group counts as big).

PROMOTION SIGNAL RULES (only include a signal with clear evidence in the text):
  creator_program / affiliate_program = a program for creators, influencers or affiliates to
      collaborate or earn commission. Dealer, distributor, retail, franchise or B2B "partner"
      pages do NOT count.
  influencer_marketing = the text shows them working with influencers/YouTubers (campaigns,
      creator collaborations). General advertising or marketing does NOT count.
  sponsors_creators    = they sponsored specific creators/videos.
  hiring_influencer_marketing / hiring_marketing = open roles for these.
  funding / product_launch / expansion = within roughly the last 12 months.

WEBSITE CHECK: does this website belong to the company described under "Already known from
discovery"? If the site is clearly a different business (e.g. a game, a film production house,
an unrelated store with a similar name), set "matches_discovery" to false.

Return:
{{
  "matches_discovery": true/false,
  "mismatch_reason": "short reason if false, else null",
  "is_real_company": true/false,
  "what_they_sell": "one line",
  "product_categories": ["..."],
  "price_range": "typical price range of their main products in India, from product pages,
                  e.g. 'Rs 999 - 4,999', or null",
  "price_min_inr": number or null,
  "price_max_inr": number or null,
  "target_customers": "who they sell to",
  "markets": "e.g. 'India', 'India + global'",
  "size_tier": "small" | "medium" | "big",
  "size_evidence": "short, e.g. '51-200 employees (LinkedIn), Series A'",
  "size_confidence": "high" | "medium" | "low",
  "employees": "e.g. '51-200' or null",
  "funding_stage": "e.g. 'Series A', 'bootstrapped', 'listed' or null",
  "promotion_signals": [{{"type": one of {promo_types}, "evidence": "short", "source": "url"}}],
  "recent_news": ["max 3 short items"],
  "summary": "one sentence"
}}"""


def promotion_score(verified: List[str], company: dict) -> tuple:
    """P from VERIFIED signals (own website / news, checked by the LLM with evidence)
    plus Step 5 discovery signals, which count as strong only with direct sponsor proof.

      1.0 = verified strong signal, or seen sponsoring similar creators / this creator
      0.6 = verified medium signal, or only discovery-level hints (listicle mentions etc.)
      0.2 = nothing
    """
    v = set(verified)
    disc_signals = set(company.get("signals") or [])
    disc_sources = set(company.get("sources") or [])
    direct_sponsor = "sponsors_creators" in disc_signals and bool(disc_sources & DIRECT_SPONSOR_SOURCES)

    if v & STRONG:
        return 1.0, "verified on website/news: " + ", ".join(sorted(v & STRONG))
    if direct_sponsor:
        return 1.0, "seen sponsoring similar creators on YouTube"
    if v & MEDIUM:
        return 0.6, "verified: " + ", ".join(sorted(v & MEDIUM))
    if disc_signals:
        return 0.6, "discovery hints only (not verified): " + ", ".join(sorted(disc_signals))
    return 0.2, "no promotion signal found"


def enrich_company(
    fc: FirecrawlClient, llm: LLMClient, models: dict, company: dict, ecfg: dict,
    exclude_domains: List[str], country: str = "IN",
) -> dict:
    name = company["name"]
    rec = {
        "name": name,
        "website": company.get("website"),
        "enriched_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "pages_scraped": [],
    }

    # 1. website
    domain = company.get("website")
    if not domain:
        domain = find_website(fc, llm, models["website_pick"], company, exclude_domains, country)
        rec["website"] = domain
        rec["website_found_by_search"] = bool(domain)
    if not domain:
        rec["status"] = "website_not_found"
        return rec

    # 2. map + pick pages
    try:
        links = fc.map(f"https://{domain}", limit=ecfg["map_limit"])
    except FirecrawlError as e:
        print(f"      map failed: {e}")
        links = []
    pages = pick_pages(domain, links, ecfg["max_pages_per_company"])

    # 3. scrape (home + contact keep header/footer so footer emails are caught)
    texts = []
    for kind, url in pages:
        try:
            d = fc.scrape(url, only_main_content=kind not in ("home", "contact"))
        except FirecrawlError as e:
            print(f"      scrape failed ({kind}): {str(e)[:120]}")
            if kind == "home" and "://www." not in url:  # some sites only load on www.
                try:
                    url = url.replace("://", "://www.", 1)
                    d = fc.scrape(url, only_main_content=False)
                    print("      retried home with www. -> ok")
                except FirecrawlError:
                    continue
            else:
                continue
        md = d.get("markdown") or ""
        if md.strip():
            texts.append((kind, url, md))
            rec["pages_scraped"].append({"kind": kind, "url": url})

    # 3b. placeholder check (before spending credits on the news search or tokens on the LLM)
    total_chars = sum(len(md) for _, _, md in texts)
    joined = " ".join(md.lower() for _, _, md in texts)
    if texts and (total_chars < ecfg.get("placeholder_min_chars", 300) or (
            total_chars < 3000 and any(p in joined for p in PLACEHOLDER_PHRASES))):
        rec["status"] = "website_placeholder"
        rec["placeholder_reason"] = f"only {total_chars} chars of text" if total_chars < 300 \
            else "page says launching/coming soon or similar"
        return rec

    # 4. news / size snippets
    try:
        news = fc.search(f"{name} company employees funding India", limit=ecfg["news_results"],
                         country=country, scrape=False)
    except FirecrawlError as e:
        print(f"      news search failed: {e}")
        news = []

    if not texts and not news:
        rec["status"] = "no_data"
        return rec

    # 5. emails (code only)
    rec["contacts"] = extract_contacts(texts, domain, name)

    # 6. LLM fields
    max_chars = ecfg["max_chars_per_page"]
    pages_txt = "\n\n".join(f"### {kind.upper()} — {url}\n{md[:max_chars]}" for kind, url, md in texts) \
        or "(no pages scraped)"
    news_txt = "\n".join(f"- {r.get('title', '')}: {r.get('description', '')} ({r.get('url', '')})"
                         for r in news) or "(none)"
    known = {
        "what_they_sell": company.get("what_they_sell"),
        "signals_from_discovery": company.get("signals"),
        "evidence": [e["text"] for e in company.get("evidence", [])][:4],
    }
    try:
        fields = llm.chat_json(
            model=models["enrichment"], system=SYSTEM_PROMPT, max_tokens=1500,
            user=USER_TEMPLATE.format(name=name, domain=domain, known=json.dumps(known, ensure_ascii=False),
                                      pages=pages_txt, news=news_txt, promo_types=PROMO_TYPES),
        )
    except Exception as e:
        rec["status"] = "llm_failed"
        rec["error"] = str(e)
        fields = {}

    signals = [s for s in fields.get("promotion_signals") or []
               if isinstance(s, dict) and s.get("type") in PROMO_TYPES]
    # A page whose URL clearly says creator/affiliate/influencer is direct evidence
    for kind, url, _ in texts:
        path = url.lower().split("://", 1)[-1]
        if kind == "promotion" and any(w in path for w in CREATOR_URL_WORDS) \
                and not any(s["type"] in ("creator_program", "affiliate_program") for s in signals):
            signals.append({"type": "creator_program", "evidence": "creator/affiliate page on own site",
                            "source": url})
    fields["promotion_signals"] = signals

    rec.update(fields)
    rec["P"], rec["P_reason"] = promotion_score([s["type"] for s in signals], company)
    if fields.get("matches_discovery") is False:
        rec["status"] = "website_mismatch"   # wrong site -> left out of scoring
    if rec.get("size_tier") not in ("small", "medium", "big"):
        rec["size_tier"] = None
    return rec