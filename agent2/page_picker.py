"""Step 6b — Choose which pages of a company site to scrape, from the Firecrawl map.

Always the homepage (brand overview + footer emails), then by keyword in the URL path:
promotion > about > contact > products > careers.

Rules:
- A keyword must START a path segment ('/contact-us', '/pages/support'), or be one word of a
  short segment ('/become-a-creator'). So a product slug like
  '/products/printer-...-does-not-support-seller-flex' does NOT count as a support page.
- Country versions: pages for India ('/in/', '/en-in/') are preferred; pages for other countries
  ('/cl/', '/bd/', '/es-es/', '/us/') are skipped. Global brands' homepage becomes '/in/' if it exists.
- Shortest matching path wins.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple
from urllib.parse import urlparse

GROUPS = [
    ("promotion", ["affiliate", "creator", "influencer", "ambassador", "collab", "partner", "sponsor"]),
    ("about", ["about", "our-story", "ourstory", "who-we-are", "company-profile"]),
    ("contact", ["contact", "reach-us", "get-in-touch", "support", "help"]),
    ("products", ["collections", "products", "shop", "category"]),
    ("careers", ["careers", "jobs", "join-us", "work-with-us"]),
]

_SKIP = (".pdf", ".jpg", ".jpeg", ".png", ".webp", ".svg", ".zip", ".mp4")

# Country codes used in URL paths / email names. 'in' (India) is deliberately NOT here.
COUNTRY_CODES = {
    "us", "uk", "gb", "ca", "au", "nz", "ie", "cl", "bd", "pk", "id", "my", "ph", "vn", "th", "sg",
    "ae", "sa", "qa", "kw", "om", "bh", "eg", "ng", "ke", "za", "ma", "tn", "br", "mx", "ar", "co",
    "pe", "ec", "es", "fr", "de", "it", "nl", "be", "pt", "pl", "cz", "ro", "hu", "gr", "se", "no",
    "dk", "fi", "at", "ch", "ru", "ua", "tr", "il", "jp", "kr", "cn", "hk", "tw", "mo", "lk", "np",
    "mm", "kh", "la", "uz", "kz", "global", "intl", "latam", "mea", "eu",
}
INDIA_LOCALES = {"in", "en-in", "en_in", "hi-in", "hi_in", "india", "en-in-"}
_LOCALE_RE = re.compile(r"^[a-z]{2}[-_][a-z]{2}$")


def _registrable(host: str) -> str:
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in ("co", "com", "net", "org", "ac", "gov") and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def registrable_domain(host: str) -> str:
    host = (host or "").lower()
    host = host[4:] if host.startswith("www.") else host
    return _registrable(host)


def _segments(path: str) -> List[str]:
    return [s for s in path.lower().split("/") if s]


def locale_of(path: str) -> Optional[str]:
    """'india' / 'other' / None, from the first path segment."""
    segs = _segments(path)
    if not segs:
        return None
    first = segs[0]
    if first in INDIA_LOCALES or first.endswith(("-in", "_in")):
        return "india"
    if first in COUNTRY_CODES or _LOCALE_RE.match(first):
        return "other"
    return None


def _keyword_match(path: str, keywords: List[str]) -> bool:
    for seg in _segments(path):
        words = re.split(r"[-_]", seg)
        for k in keywords:
            if seg.startswith(k):
                return True
            if len(words) <= 4 and k in words:
                return True
    return False


def pick_pages(domain: str, links: List[dict], max_pages: int = 5) -> List[Tuple[str, str]]:
    """Returns [(kind, url), ...] with kind in home/promotion/about/contact/products/careers."""
    site = registrable_domain(domain)
    urls = []
    for l in links:
        u = l.get("url") if isinstance(l, dict) else l
        if not u:
            continue
        p = urlparse(u)
        if registrable_domain(p.netloc) != site or p.path.lower().endswith(_SKIP):
            continue
        if locale_of(p.path) == "other":
            continue  # another country's version of the site
        urls.append(u)

    # Homepage: India version if the site has one (oppo.com/in/), else the root
    india_homes = [u for u in urls if locale_of(urlparse(u).path) == "india"
                   and len(_segments(urlparse(u).path)) == 1]
    home = min(india_homes, key=len) if india_homes else f"https://{domain}"
    picked = [("home", home)]
    used = {home.rstrip("/")}

    for kind, keywords in GROUPS:
        if len(picked) >= max_pages:
            break
        matches = [u for u in urls if _keyword_match(urlparse(u).path, keywords)
                   and u.rstrip("/") not in used]
        if matches:
            # India pages first, then shortest path
            best = min(matches, key=lambda u: (0 if locale_of(urlparse(u).path) == "india" else 1,
                                               len(urlparse(u).path), u))
            picked.append((kind, best))
            used.add(best.rstrip("/"))
    return picked