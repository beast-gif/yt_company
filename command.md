# Commands

Run everything from the project root, with the venv active.
`-u` makes output appear live. `--no-whisper` (captions only) makes first tests much faster.

---

## Mode 1: Brief → YouTubers
Describe the YouTuber you need. Agent 1 finds, analyzes and ranks them.

```bash
python -u run_find_youtubers.py "gym YouTuber who makes videos in English, medium size, campaign budget Rs 50,000"
```

| Option | Example | Meaning |
|---|---|---|
| `--max-channels` | `--max-channels 3` | How many channels to fully analyze (default 5) |
| `--no-whisper` | | Captions only, skip Whisper |

What you can write in the brief: niche, language, size (`small`, `medium`, `large`, `100K`, `1-2M`), campaign budget, audience (who / what they can afford).

Output: `data/reports/youtubers_<brief>.json` and `.csv`

---

## Mode 2: Brief → Companies
Describe the companies you want. Agent 2 finds, researches and ranks them.

```bash
python -u run_find_companies.py "small fitness supplement brands in India looking for promotion" --max-companies 10
```

| Option | Example | Meaning |
|---|---|---|
| `--max-companies` | `--max-companies 10` | How many to research in Step 6 (≈7 Firecrawl credits each) |
| `--reuse-candidates` | | Skip the web search; reuse the saved list for the same brief (saves ≈120–140 credits) |
| `--no-youtube` | | Skip YouTube sponsor mining (saves ≈200 quota units) |

Brief options: size (`small`, `medium`, `big`), "looking for promotion" (keeps only companies with a promotion signal), customer budget ("customers spend Rs 1,000-3,000" adds price fit).

Re-run the same brief cheaply:
```bash
python -u run_find_companies.py "small fitness supplement brands in India looking for promotion" --max-companies 10 --reuse-candidates
```

Output: `data/reports/companies_<brief>.json` and `.csv`

---

## Mode 3: YouTuber → Companies
Agent 1 builds the creator's profile, then Agent 2 finds companies for it. Run the steps in order.

```bash
# 1. Fetch the channel (note the channel ID printed in "Saved -> data\raw\<CHANNEL_ID>.json")
python -u run_step1.py --name "@techwithyeshshorts"

# 2-4. Transcripts, video analysis, profile
python -u run_step2.py --channel-id <CHANNEL_ID>
python -u run_step3.py --channel-id <CHANNEL_ID>
python -u run_step4.py --channel-id <CHANNEL_ID>

# 5-7. Find companies, research them, score + report
python -u run_step5.py --channel-id <CHANNEL_ID>
python -u run_step6.py --channel-id <CHANNEL_ID> --max-companies 15
python -u run_step7.py --channel-id <CHANNEL_ID>
```

Step 1 can also search by description instead of a name:
```bash
python -u run_step1.py --context "budget phone review telugu" --tier small
```

| Script | Options |
|---|---|
| `run_step1.py` | `--name "@handle"` / `"Channel Name"` / channel ID, or `--context "..."` with `--tier small \| medium \| large \| 100K \| 1-2M` |
| `run_step2.py` | `--channel-id`, `--no-whisper` |
| `run_step3.py` | `--channel-id`, `--redo` (re-analyze) |
| `run_step4.py` | `--channel-id`, `--relabel` (re-label comments) |
| `run_step5.py` | `--channel-id` (required), `--no-youtube` |
| `run_step6.py` | `--channel-id`, `--max-companies N`, `--refresh`, `--refresh-only "A,B"`, `--clear-failed` |
| `run_step7.py` | `--channel-id` |

Output: `data/reports/report_<CHANNEL_ID>.json` and `.csv`

---

## Mode 4: Company → YouTubers
Agent 2 researches the company, then Agent 1 finds creators whose audience fits it.

```bash
python -u run_company_to_youtubers.py naturaltein.in --max-channels 3 --no-whisper
```

| Option | Example | Meaning |
|---|---|---|
| (first argument) | `naturaltein.in` or `"Fire-Boltt"` | Company website (best) or name |
| `--language` | `--language Hindi` | Only creators in this language. Without it, the AI may assume one; the report says so. |
| `--creator-size` | `--creator-size medium`, `100K`, `50K-500K` | Creator size (default `1K-1M` = small + medium) |
| `--max-channels` | `--max-channels 3` | How many creators to fully analyze (default 5) |
| `--name` | `--name "Naturaltein"` | Nicer display name when giving a website |
| `--no-whisper` | | Captions only |
| `--refresh` | | Re-research the company even if cached |

Output: `data/reports/youtubers_for_<company>.json` and `.csv`

---

## Maintenance
```bash
# Remove cached companies whose research failed (e.g. after running out of credits)
python -u run_step6.py --clear-failed

# Re-research specific companies (e.g. after fixing website_overrides)
python -u run_step6.py --channel-id <ID> --refresh-only "MONJAY,AI+"

# Check which LLM provider is configured
python -c "import yaml; print(yaml.safe_load(open('config.yaml'))['llm']['base_url'])"
```
