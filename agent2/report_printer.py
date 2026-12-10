"""Pretty terminal report for Step 7 (uses the 'rich' library).

Layout:
  ┌ creator panel: name, subs, tier, niche, buying power, formula ┐
  SMALL / MEDIUM / BIG tables: rank, company, score (colored), N P A, price, email, why it fits
  off-niche + not-scored lists at the end
"""
from __future__ import annotations

from typing import Dict, List

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

SIZE_ORDER = ["small", "medium", "big"]
SIZE_STYLE = {"small": "bold green", "medium": "bold yellow", "big": "bold magenta"}


def _score_text(score: float) -> Text:
    style = "bold green" if score >= 65 else ("yellow" if score >= 45 else "red")
    return Text(f"{score:.1f}", style=style)


def _part(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def print_report(report: dict, groups: Dict[str, List[dict]], console: Console = None) -> None:
    console = console or Console()
    if "request" in report:            # Mode 2: built from a brief, no creator
        f = report.get("filters") or {}
        head = Text()
        head.append("Request: ", style="bold")
        head.append(f"{report['request']}\n")
        head.append("Looking for: ", style="bold")
        head.append(f"{f.get('niche_text')}\n")
        head.append("Company size: ", style="bold")
        head.append(f"{f.get('company_size') or 'any (small first)'}   ")
        head.append("Promotion only: ", style="bold")
        head.append(f"{'yes' if f.get('promotion_only') else 'no'}\n")
        head.append("Score: ", style="bold")
        head.append(report["formula"], style="dim")
        console.print(Panel(head, title="Company matches", border_style="cyan", expand=True))
        _print_groups(report, groups, console)
        return
    cr = report["creator"]
    subs = f"{cr['subscribers']:,}" if cr.get("subscribers") is not None else "hidden"

    header = Text()
    header.append(f"{cr['title']}", style="bold cyan")
    header.append(f"  {cr.get('handle') or ''}\n", style="dim")
    header.append("Subscribers: ", style="bold")
    header.append(f"{subs}   ")
    header.append("Tier: ", style="bold")
    header.append(f"{cr.get('size_tier') or '-'}\n")
    header.append("Niche: ", style="bold")
    header.append(f"{cr.get('niche_text')}\n")
    header.append("Audience buying power: ", style="bold")
    header.append(f"{cr.get('buying_power') or '-'}\n")
    header.append("Score: ", style="bold")
    header.append(report["formula"], style="dim")
    console.print(Panel(header, title="Company matches", border_style="cyan", expand=True))
    _print_groups(report, groups, console)


def _print_groups(report: dict, groups: Dict[str, List[dict]], console: Console) -> None:
    for size in SIZE_ORDER:
        rows = groups.get(size) or []
        if not rows:
            continue
        table = Table(
            title=f"{size.upper()} COMPANIES ({len(rows)})", title_style=SIZE_STYLE[size],
            box=box.SIMPLE_HEAVY, show_lines=True, expand=True,
        )
        table.add_column("#", justify="right", width=3)
        table.add_column("Company", style="bold", min_width=14)
        table.add_column("Score", justify="right", width=6)
        table.add_column("N", justify="right", width=5)
        table.add_column("P", justify="right", width=4)
        table.add_column("A", justify="right", width=5)
        table.add_column("Price", min_width=12)
        table.add_column("Contact", min_width=18)
        table.add_column("Why it fits / notes", ratio=2)

        for r in rows:
            company = Text(r["name"])
            if r.get("website"):
                company.append(f"\n{r['website']}", style="dim")
            contact = r.get("best_email") or (r.get("contact_page") and "contact page") or "-"
            notes = Text(r.get("why_fit") or "")
            notes.append(f"\nP: {r.get('P_reason') or '-'}", style="dim")
            if r.get("size_note"):
                notes.append(f"\nSize: {r['size_note']}", style="dim")
            if r.get("low_data"):
                notes.append("\n⚠ low data", style="bold red")
            table.add_row(
                str(r["rank_in_group"]), company, _score_text(r["score"]),
                _part(r["N"]), f"{r['P']:.1f}", _part(r["A"]),
                str(r.get("price_range") or "-"), contact, notes,
            )
        console.print(table)

    if report.get("off_niche"):
        console.print("[bold]Off-niche (not ranked):[/bold] " + ", ".join(
            f"{r['name']} (N {r['N']:.2f})" for r in report["off_niche"]))
    if report.get("other_sizes"):
        console.print("[bold]Other sizes than requested (not ranked):[/bold] " + ", ".join(
            f"{r['name']} ({r['size_tier']})" for r in report["other_sizes"]))
    if report.get("no_promotion_signal"):
        console.print("[bold]No promotion signal (not ranked):[/bold] " + ", ".join(
            f"{r['name']} (P {r['P']:.1f})" for r in report["no_promotion_signal"]))
    if report.get("not_scored"):
        console.print("[bold]Not scored:[/bold] " + ", ".join(
            f"{r['name']} ({r['status']})" for r in report["not_scored"]))
    console.print("[dim]N = niche match (company's products vs the creator/brief) | "
                  "P = promotion intent: 1.0 sponsors creators / creator program, 0.6 funding / launch / "
                  "marketing hiring, 0.2 nothing found | "
                  "A = audience fit (price fit + customer match); '-' when not used[/dim]")
    console.print("[dim]Score colors: green ≥ 65, yellow 45–65, red < 45[/dim]")