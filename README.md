# YouTuber ↔ Brand Matcher

Two connected AI agents for influencer marketing:

- **Agent 1 – YouTuber Analyzer**: reads a creator's last 12 videos (transcripts, stats, comments) and builds a profile: niche, audience, buying power, reach, engagement, past sponsors.
- **Agent 2 – Company Finder**: finds companies in the same niche that want promotion, researches each one (website, size, prices, promotion signals, contact emails) and scores how well it fits.

The agents work alone or together, in either direction:

| Mode | You give | You get | Agents |
|---|---|---|---|
| 1 | A description of a YouTuber ("gym, English, medium") | Ranked YouTubers | Agent 1 |
| 2 | A description of companies ("small supplement brands looking for promotion") | Ranked companies | Agent 2 |
| 3 | A specific YouTuber | Companies that fit them | Agent 1 → Agent 2 |
| 4 | A specific company | YouTubers that fit it | Agent 2 → Agent 1 |

Exact commands for every mode: see **[COMMANDS.md](COMMANDS.md)**.

---

## Setup

### 1. Install
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
The first run also downloads two free local models: Whisper `small` (~480 MB, speech-to-text) and `all-MiniLM-L6-v2` (~90 MB, embeddings).

### 2. API keys → `.env`
Copy `.env.example` to `.env` and fill in:

| Key | Where to get it | Used for |
|---|---|---|
| `YOUTUBE_API_KEY` | Google Cloud Console → enable **YouTube Data API v3** → Credentials → API key (Public data) | Channels, videos, comments, sponsor mining |
| `VAAYA_API_KEY` | vaaya.ai → API keys (needs balance) | All LLM calls (`openai/gpt-4o-mini`) |
| `FIRECRAWL_API_KEY` | firecrawl.dev → API keys | Web search + reading company websites |
| `TRANSCRIPT_PROXY_URL` | optional | Only if YouTube blocks caption requests from your IP |

`.env` is in `.gitignore`. Never commit it.

### 3. Settings → `config.yaml`
All settings live in one file: models, tiers, weights, limits, cache times. Change behaviour there, not in the code.

---

## How it works

### Agent 1 – YouTuber Analyzer (Steps 1–4)
| Step | Script | What it does |
|---|---|---|
| 1 | `run_step1.py` | YouTube Data API: channel, last 12 videos, top comments |
| 2 | `run_step2.py` | Transcripts: YouTube captions → fallback Whisper (local) |
| 3 | `run_step3.py` | LLM analysis of each video: category, format, brands, sponsors, language, prices |
| 4 | `run_step4.py` | Comment labels + metrics (in code) + one LLM call for the final profile |

### Agent 2 – Company Finder (Steps 5–7)
| Step | Script | What it does |
|---|---|---|
| 5 | `run_step5.py` | Finds candidate companies: Firecrawl web search + YouTube sponsor mining, relevance check, small/medium/big slots |
| 6 | `run_step6.py` | Researches each company: map site → scrape 5 pages → news search → emails (code) → LLM fields → P |
| 7 | `run_step7.py` | Match Score + report (terminal table, JSON, CSV) |

### Mode scripts
| Script | Mode |
|---|---|
| `run_find_youtubers.py` | 1: brief → YouTubers |
| `run_find_companies.py` | 2: brief → companies |
| Steps 1–7 in order | 3: YouTuber → companies |
| `run_company_to_youtubers.py` | 4: company → YouTubers |

---

## Scoring

### Creator size (by subscribers)
| Tier | Subscribers |
|---|---|
| small | 1K – 100K |
| medium | 100K – 1M |
| large | 1M+ |

You can also give a number (`100K` = ±50%) or a range (`1-2M`).

### Company → for a creator (Modes 2, 3)
```
Match Score = 100 × (0.45·N + 0.30·P + 0.25·A)
```
- **N – niche match**: embedding similarity between the creator's niche and the company's products, stretched to 0–1.
- **P – promotion intent**:
  - 1.0 = verified creator/affiliate program, influencer campaigns, or seen sponsoring similar creators
  - 0.6 = funding, product launch, marketing hiring, or unverified hints
  - 0.2 = nothing found
- **A – audience fit** = 0.5 × price fit + 0.5 × audience match.
  - Price fit compares the creator's audience buying power with the company's prices.
  - Audience match is an LLM comparison of viewers vs the company's customers.

Mode 2 without an audience budget uses `100 × (0.60·N + 0.40·P)`.

Companies are grouped **small → medium → big** and sorted by score inside each group. Company size is not part of the score. The share of discovery slots per company size depends on the creator's size (see `discovery.size_shares`).

### YouTuber → for a brief or company (Modes 1, 4)
```
Score = 100 × (0.45·N + 0.30·Q + 0.25·A)
Q = 0.5·min(engagement/6%, 1) + 0.3·min(view-to-sub/0.5, 1) + 0.2·min(uploads-per-week/3, 1)
```
- **Engagement rate** = (likes + comments) ÷ views, median over the videos. Dislikes and shares are not public.
- **Quality is shown for every creator**; nobody is removed for low quality.
- **A** in Mode 4 = 0.5 × audience fit + 0.5 × price fit (can the viewers afford the company's products).
- Creators that are off-niche, in the wrong language or over budget are listed separately, not deleted.
- The campaign budget filter is off until `find_youtubers.rate_inr_per_1000_views` is set.

---

## Outputs (`data/`, not committed)
| Folder | Contents |
|---|---|
| `data/raw/` | Step 1: channel + videos + comments |
| `data/transcribed/` | Step 2: + transcripts |
| `data/analyzed/` | Step 3: + per-video analysis (+ comment-label cache) |
| `data/profiles/` | Step 4: final creator profiles (reused for 14 days) |
| `data/companies/` | Step 5: candidate companies |
| `data/enriched/` | Step 6: researched companies; `companies/` is a per-company cache (30 days, shared across runs) |
| `data/reports/` | Final reports: `.json` (everything) + `.csv` (opens in Excel / Google Sheets) |

---

## Costs (rough)
| Service | Typical use |
|---|---|
| YouTube Data API | free, 10,000 units/day. A channel ≈ 16 units, a search = 100 units, a mode run ≈ 350 |
| Firecrawl | free plan 1,000 credits/month. Discovery ≈ 120–140, each researched company ≈ 6–8; cached companies cost 0 |
| Vaaya (gpt-4o-mini) | small: about 20–40k tokens per creator profile, about 1 call per company |
| Whisper / embeddings | free, run locally |

If Vaaya or Firecrawl runs out, the run stops with one clear line. Finished work stays cached, and failed research is never reused.

---

## Manual corrections
In `config.yaml` → `enrichment.website_overrides`:
```yaml
website_overrides:
  "MONJAY": null          # exclude this company
  "Some Brand": brand.in  # force this website
```

---

## Troubleshooting
| Problem | Fix |
|---|---|
| Script prints nothing | The file was saved incomplete. Re-download it and check its size. |
| `IpBlocked` for captions | Wait, raise `transcripts.request_delay_seconds`, or set a proxy. Whisper is used meanwhile. |
| `STOPPED: … out of balance / credits` | Top up Vaaya, or wait for Firecrawl's monthly refresh, then re-run. |
| Old failed companies keep showing | `python -u run_step6.py --clear-failed` |
| Wrong company website | Add it to `website_overrides` and re-run with `--refresh-only "<name>"` |
| Model name rejected | Copy the exact model name from Vaaya's model list into the `llm.models` lines |
