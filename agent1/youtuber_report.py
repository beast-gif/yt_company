"""Pretty terminal report for ranked YouTubers (Mode 1, later Mode 4)."""
from __future__ import annotations

from typing import List

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _score_text(score: float) -> Text:
    style = "bold green" if score >= 65 else ("yellow" if score >= 45 else "red")
    return Text(f"{score:.1f}", style=style)


def print_youtuber_report(report: dict, console: Console = None) -> None:
    console = console or Console()
    head = Text()
    head.append("Request: ", style="bold")
    head.append(f"{report['request']}\n")
    f = report["filters"]
    head.append("Filters: ", style="bold")
    lang = f.get("language") or "any"
    if f.get("language") and f.get("language_source"):
        lang += f" ({f['language_source']})"
    head.append(f"niche '{f.get('niche_text')}' | language {lang} | "
                f"size {report['size_range']} | budget "
                f"{('Rs ' + format(int(f['campaign_budget_inr']), ',')) if f.get('campaign_budget_inr') else 'not given'}\n")
    head.append("Score: ", style="bold")
    head.append(report["formula"], style="dim")
    console.print(Panel(head, title="YouTuber matches", border_style="cyan", expand=True))

    rows: List[dict] = report["youtubers"]
    table = Table(box=box.SIMPLE_HEAVY, show_lines=True, expand=True)
    for col, kw in [("#", {"justify": "right", "width": 3}), ("Creator", {"min_width": 16}),
                    ("Score", {"justify": "right", "width": 6}), ("N", {"justify": "right", "width": 5}),
                    ("Q", {"justify": "right", "width": 5}), ("A", {"justify": "right", "width": 5}),
                    ("Quality factors", {"min_width": 22}), ("Subs / views", {"min_width": 14}),
                    ("Why / notes", {"ratio": 2})]:
        table.add_column(col, **kw)

    for i, r in enumerate(rows, 1):
        creator = Text(r["title"], style="bold")
        creator.append(f"\n{r.get('handle') or ''}", style="dim")
        creator.append(f"\n{r.get('language') or '-'}", style="dim")
        qf = r["quality_factors"]
        quality = (f"engagement {qf['engagement_rate']:.2%}\nview/sub {qf['view_to_sub']:.2f}\n"
                   f"uploads/wk {qf['uploads_per_week']}")
        subs = f"{r['subscribers']:,}" if r.get("subscribers") is not None else "hidden"
        reach = f"{subs} subs\n{r['median_views']:,} median views"
        if r.get("est_cost_inr") is not None:
            reach += f"\n~Rs {r['est_cost_inr']:,}/video"
        notes = Text(r.get("why") or "")
        if r["language_match"] == "mixed":
            notes.append("\nlanguage: mixed (not purely the requested language)", style="yellow")
        notes.append(f"\n{r.get('summary') or ''}", style="dim")
        table.add_row(str(i), creator, _score_text(r["score"]), f"{r['N']:.2f}", f"{r['Q']:.2f}",
                      f"{r['A']:.2f}", quality, reach, notes)
    console.print(table)

    for key, label in (("off_niche", "Off-niche"), ("language_mismatch", "Wrong language"),
                       ("over_budget", "Over budget")):
        if report.get(key):
            console.print(f"[bold]{label} (not ranked):[/bold] " +
                          ", ".join(r["title"] for r in report[key]))
    if report.get("budget_note"):
        console.print(f"[dim]{report['budget_note']}[/dim]")
    a_meaning = ("A = audience fit: 0.5 x do the viewers match the company's customers "
                 "+ 0.5 x can they afford its prices") if "company" in report else \
                "A = audience fit: do the viewers match who the brief asks for"
    console.print("[dim]N = niche match (creator's content vs what's needed) | "
                  "Q = creator quality: 0.5 x engagement/6% + 0.3 x view-to-sub/0.5 + 0.2 x uploads-per-week/3 | "
                  f"{a_meaning}[/dim]")
    console.print("[dim]Score colors: green ≥ 65, yellow 45–65, red < 45. "
                  "Quality is shown for every creator; nobody is removed for low quality.[/dim]")