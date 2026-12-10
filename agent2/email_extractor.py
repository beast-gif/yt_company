"""Step 6c — Pull contact emails from a company's OWN pages (code only, no LLM).

Kept   : role-based addresses (collab@, marketing@, info@, support@ ...)
Skipped: addresses that look like a specific person (rahul.sharma@), no-reply, legal/privacy,
         HR/careers, image file names, and domains unrelated to the company.
Priority: partnerships (1) > press (2) > business (3) > support (4)
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .candidates import name_key
from .page_picker import COUNTRY_CODES, registrable_domain

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

TYPES = [  # (type, priority, keywords in the local part)
    ("partnerships", 1, ["collab", "partner", "influencer", "creator", "affiliate", "marketing",
                         "brand", "sponsor", "promotion", "growth", "alliances"]),
    ("press", 2, ["press", "media", "pr", "news", "communications", "comms"]),
    ("business", 3, ["info", "hello", "contact", "business", "sales", "enquir", "inquir", "hi",
                     "team", "connect", "bd", "biz", "corporate", "office"]),
    ("support", 4, ["support", "care", "help", "customer", "service", "cs", "feedback",
                    "grievance", "order", "warranty", "returns"]),
]
SKIP_LOCAL = ["noreply", "no-reply", "donotreply", "privacy", "legal", "dpo", "abuse", "hr",
              "career", "jobs", "recruit", "hiring", "talent", "investor", "compliance", "example"]
FREE_PROVIDERS = {"gmail.com", "outlook.com", "yahoo.com", "yahoo.in", "hotmail.com",
                  "rediffmail.com", "zohomail.in", "zoho.com", "proton.me", "icloud.com"}
IMAGE_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp"}


def _classify(local: str) -> Optional[Tuple[str, int]]:
    l = local.lower()
    if any(s in l for s in SKIP_LOCAL):
        return None
    tokens = re.split(r"[._+-]", l)
    for t, prio, kws in TYPES:
        for k in kws:
            # short words (pr, hi, cs, bd) must be a whole token, so 'himanshu@' or 'products@'
            # are not mistaken for 'hi@' / 'pr@'
            if l == k or k in tokens or (len(k) >= 4 and l.startswith(k)):
                return t, prio
    return None  # no role word -> probably a person -> skip


def _domain_ok(email_domain: str, company_domain: str, company_name: str) -> bool:
    ed = email_domain.lower()
    if ed in FREE_PROVIDERS:  # small D2C brands often use gmail on their own contact page
        return True
    if registrable_domain(ed) == registrable_domain(company_domain):
        return True
    # Brand's own variant domain (e.g. mivi.co.in for mivi.in) - only Indian or .com variants,
    # so regional sites like oppo-aed.cl (Chile) are rejected
    key = name_key(company_name)
    if len(key) >= 4 and key in ed.replace("-", "").replace(".", ""):
        return ed.endswith((".in", ".com"))
    return False


def _other_country(local: str, domain: str) -> bool:
    """service.bd@vivo.com (Bangladesh) or service@pk.vivo.com (Pakistan) -> True.
    A lone 'bd@' is business development, so a country code only counts next to another word."""
    tokens = re.split(r"[._+-]", local.lower())
    if len(tokens) >= 2 and any(t in COUNTRY_CODES for t in tokens):
        return True
    labels = domain.lower().split(".")
    return len(labels) >= 3 and labels[0] in COUNTRY_CODES


def extract_contacts(pages: List[Tuple[str, str, str]], company_domain: str, company_name: str) -> dict:
    """pages: [(kind, url, markdown)] -> {'best_email', 'emails': [...], 'contact_page'}"""
    found = {}
    contact_page = None
    for kind, url, md in pages:
        if kind == "contact" and not contact_page:
            contact_page = url
        for raw in EMAIL_RE.findall(md or ""):
            email = raw.strip(".").lower()
            local, _, dom = email.partition("@")
            if dom.rsplit(".", 1)[-1] in IMAGE_TLDS:
                continue
            cls = _classify(local)
            if not cls or not _domain_ok(dom, company_domain, company_name):
                continue
            if _other_country(local, dom):
                continue
            if email not in found:
                found[email] = {"email": email, "type": cls[0], "priority": cls[1], "found_on": url}

    emails = sorted(found.values(), key=lambda e: (e["priority"], e["email"]))
    return {
        "best_email": emails[0]["email"] if emails else None,
        "emails": emails,
        "contact_page": contact_page,
    }