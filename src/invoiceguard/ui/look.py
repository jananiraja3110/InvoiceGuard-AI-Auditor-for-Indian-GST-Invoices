"""The InvoiceGuard look: the style sheet, plus small HTML pieces for things Streamlit has no element for (rings,
timeline, pills). Colours of normal elements come from .streamlit/config.toml.

Supplier names, numbers and messages come from scanned documents, so every value is escaped here before it is shown.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import NamedTuple

import streamlit as st

ASSETS = Path(__file__).parent / "assets"

# Chart colours with a meaning (always shown together with a text label).
NOT_DUE, LATE, LATER, LATEST = "#12A594", "#E3A33A", "#E8803F", "#E5504C"


class Event(NamedTuple):
    icon: str
    title: str
    detail: str = ""
    when: str = ""
    tone: str = "teal"  # teal | amber | red | grey


def load_style() -> None:
    st.html(ASSETS / "style.css")


def icon(name: str) -> str:
    """A Material icon from the font Streamlit ships. Decoration only, so screen readers skip it."""
    return f'<span class="ig-ms" aria-hidden="true" translate="no">{escape(name)}</span>'


def dot(tone: str = "green") -> str:
    return f'<span class="ig-dot {escape(tone)}" aria-hidden="true"></span>'


def pill(text: str, tone: str = "teal", icon_name: str | None = None) -> str:
    return f'<span class="ig-pill {escape(tone)}">{icon(icon_name) if icon_name else ""}{escape(text)}</span>'


def head(title: str, extra: str = "") -> str:
    """The title line of a card. `extra` is HTML made by the functions in this file."""
    return f'<div class="ig-head"><span class="ig-name" title="{escape(title)}">{escape(title)}</span>{extra}</div>'


def _ring(css: str, centre: str, caption: str, label: str, size: int) -> str:
    small = f"<small>{escape(caption)}</small>" if caption else ""
    return (f'<div class="ig-ring" style="{css};--size:{int(size)}px" role="img" aria-label="{escape(label)}">'
            f"<div><b>{escape(centre)}</b>{small}</div></div>")


def ring(share: float | None, centre: str, caption: str = "", *, label: str, size: int = 78) -> str:
    """A progress ring: the coloured part is `share` (0 to 1); None draws an empty ring."""
    p = 0.0 if share is None else max(0.0, min(1.0, share)) * 100
    return _ring(f"--p:{p:.1f};--w:{p:.1f};--f:{p:.1f}", centre, caption, label, size)


def split_ring(good: int, warn: int, bad: int, centre: str, caption: str = "", *, label: str, size: int = 78) -> str:
    """One whole split into good (teal), warning (amber) and bad (red) parts."""
    total = good + warn + bad
    p, w, f = (100 * x / total if total else 0.0 for x in (good, good + warn, total))
    return _ring(f"--p:{p:.1f};--w:{w:.1f};--f:{f:.1f}", centre, caption, label, size)


def legend(rows: list[tuple[str, str, int]]) -> str:
    """Rows of (dot colour, name, number)."""
    return '<div class="ig-legend">' + "".join(
        f"<div>{dot(tone)}{escape(name)}<b>{int(n)}</b></div>" for tone, name, n in rows) + "</div>"


def ring_with_legend(ring_html: str, legend_html: str, foot: str = "") -> str:
    return (f'<div class="ig-inner">{ring_html}{legend_html}</div>'
            + (f'<div class="ig-foot">{escape(foot)}</div>' if foot else ""))


def timeline(events: list[Event]) -> str:
    rows = []
    for e in events:
        note = f'<span class="ig-note">{escape(e.detail)}</span>' if e.detail else ""
        when = f"<time>{escape(e.when)}</time>" if e.when else ""
        rows.append(f'<li class="{escape(e.tone)}"><span class="ig-tl">{icon(e.icon)}</span>'
                    f'<div class="ig-what"><b>{escape(e.title)}</b>{note}{when}</div></li>')
    return f'<ol class="ig-timeline">{"".join(rows)}</ol>'


def issue(title: str, message: str, *, error: bool) -> str:
    return (f'<div class="ig-issue {"red" if error else "amber"}">{icon("warning" if error else "error")}'
            f'<div><b>{escape(title)}</b><span class="ig-note">{escape(message)}</span></div></div>')


def steps(items: list[tuple[str, str, str]]) -> str:
    """Rows of (icon, title, text) side by side: how the app works."""
    return '<div class="ig-steps">' + "".join(
        f'<div><span class="ig-tl">{icon(i)}</span><div><b>{escape(t)}</b><span>{escape(d)}</span></div></div>' for i, t, d in items) + "</div>"


def crumbs(*parts: str) -> str:
    """The path in front of the page title, for example InvoiceGuard > Invoices >."""
    arrow = icon("chevron_right")
    return '<div class="ig-crumbs">' + arrow.join(f"<span>{escape(p)}</span>" for p in parts) + arrow + "</div>"


def model_pill(name: str, ok: bool) -> str:
    return f'<div class="ig-model">AI model {dot("green" if ok else "amber")}<b>{escape(name)}</b></div>'


def status_card(ok: bool, confidence: float | None, waiting: int) -> str:
    """The card at the bottom of the sidebar. It shows only facts that were really checked."""
    if ok:
        line, sub = f"<div>AI model installed {dot()}</div>", "Runs on this computer"
    else:
        line, sub = f"<div>AI model not found {dot('amber')}</div>", "Using basic rules instead"
    more = ""
    if confidence is not None:
        more = (f"<p>Average AI confidence<strong>{confidence:.1%}</strong>"
                f"on {waiting} invoice{'s' if waiting != 1 else ''} waiting for review</p>")
    return f'<div class="ig-status"><b>System status</b>{line}{escape(sub)}{more}</div>'
