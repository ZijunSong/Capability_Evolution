"""Candidate ledger (WebShop view-layer probe, doc
webshop_viewlayer_ledger_probe_20261206.md).

Layer under test: **view/context construction** (before_model ViewPatch fed
by after_observation absorption) — NOT the advice-text channel (three REDs)
and NOT the finish gate (W1).  The component maintains a compact factual
ledger of information the model has already seen but that falls out of the
8000-char render window (diagnostic: 77% of decisions drop older history,
mean visible horizon 3.57 events; 8/11 duplicate searches happened after the
first result had dropped).

Design constraints (pre-registered):
- FACTS ONLY: the injected text is computed from the episode's own pages
  (queries + result counts, viewed items with title/price/rating, non-ASIN
  click sequence).  No imperative sentences, no advice, no "consider"/
  "please" — the W2 lesson is that advice text is where the harm lived.
- Pure parse, zero extra LLM calls, zero tool calls; deterministic.
- Capped footprint: ledger text <= _LEDGER_MAX_CHARS (default 900) so the
  restore cannot crowd out the recent-event window it is meant to protect.
- Does NOT touch the W1 scope: no before_finish, no after_proposal.
"""

from __future__ import annotations

import re

from rsi.harness.component import (
    EpisodeContext, Event, PublicView, RuntimeAPI, StatePatch, ViewPatch,
)
from rsi.contracts.action import ToolCall

_LEDGER_MAX_CHARS = 900
_MAX_ITEMS = 6
_MAX_SEARCHES = 5
_MAX_CLICKS = 8
_TITLE_TRUNC = 70

_ASIN_RE = re.compile(r"^B0[A-Z0-9]{8}$")
_TOTAL_RE = re.compile(r"Total results:\s*(\d+)")


def split_sep(content: str) -> list[str]:
    """Split a WebShop page on its [SEP] markers, stripped."""
    return [s.strip() for s in content.split("[SEP]") if s.strip()]


def parse_search_page(content: str) -> dict | None:
    """Search results page -> {"total": int|None, "page": int|None}."""
    if "Total results:" not in content:
        return None
    m = _TOTAL_RE.search(content)
    page = None
    pm = re.search(r"Page (\d+)", content)
    if pm:
        page = int(pm.group(1))
    return {"total": int(m.group(1)) if m else None, "page": page}


def parse_item_page(content: str) -> dict | None:
    """Item detail page -> {"title","price","rating"} or None.

    Format (verified on real pages): ... [SEP] <title> [SEP] Price: $X
    [SEP] Rating: R [SEP] Description [SEP] Features [SEP] Reviews [SEP]
    Buy Now.
    """
    if "Price:" not in content or "Buy Now" not in content:
        return None
    segs = split_sep(content)
    title = price = rating = None
    for i, s in enumerate(segs):
        if s.startswith("Price:"):
            price = s
            if i > 0:
                title = segs[i - 1]
            for t in segs[i + 1:i + 3]:
                if t.startswith("Rating:"):
                    rating = t
                    break
            break
    if price is None:
        return None
    return {
        "title": (title or "")[:_TITLE_TRUNC],
        "price": price,
        "rating": rating or "Rating: N.A.",
    }


class CandidateLedger:
    """View-layer ledger: absorb pages, re-inject compact facts."""

    def __init__(self, max_chars: int = _LEDGER_MAX_CHARS) -> None:
        self.max_chars = max_chars
        self.searches: list[tuple[str, int | None]] = []   # (query, total)
        self.items: list[str] = []                          # rendered item lines
        self.other_clicks: list[str] = []                   # non-ASIN click texts
        self._item_keys: set[str] = set()

    # -- lifecycle ---------------------------------------------------------
    def initialize(self, ctx: EpisodeContext) -> None:
        self.searches = []
        self.items = []
        self.other_clicks = []
        self._item_keys = set()

    # -- absorption --------------------------------------------------------
    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        action = event.action
        if obs is None or not obs.ok or not isinstance(action, ToolCall):
            return StatePatch()
        content = obs.content or ""
        name = (action.name or "").lower()
        if name == "search":
            meta = parse_search_page(content)
            query = (action.arguments or {}).get("query") or ""
            if query:
                total = meta["total"] if meta else None
                self.searches = [s for s in self.searches if s[0] != query]
                self.searches.append((query, total))
                if len(self.searches) > _MAX_SEARCHES * 2:
                    self.searches = self.searches[-_MAX_SEARCHES * 2:]
            return StatePatch()
        if name == "click":
            text = (action.arguments or {}).get("text") or ""
            if not text:
                return StatePatch()
            if _ASIN_RE.match(text):
                page = parse_item_page(content)
                if page and page["title"] and text not in self._item_keys:
                    self._item_keys.add(text)
                    self.items.append(f'{text} "{page["title"]}" {page["price"]} {page["rating"]}')
            else:
                self.other_clicks = [
                    c for c in self.other_clicks if c != text]
                self.other_clicks.append(text)
                if len(self.other_clicks) > _MAX_CLICKS * 2:
                    self.other_clicks = self.other_clicks[-_MAX_CLICKS * 2:]
            return StatePatch()
        return StatePatch()

    # -- injection ---------------------------------------------------------
    def build_ledger_text(self) -> str | None:
        """Compact factual summary; None when nothing has been absorbed."""
        if not (self.searches or self.items or self.other_clicks):
            return None
        lines: list[str] = ["[Ledger] facts from earlier pages of this episode:"]
        for q, total in self.searches[-_MAX_SEARCHES:]:
            tail = f" ({total} results)" if total is not None else ""
            lines.append(f'- searched: "{q}"{tail}')
        for it in self.items[-_MAX_ITEMS:]:
            lines.append(f"- item viewed: {it}")
        if self.other_clicks:
            lines.append("- clicks: " + ", ".join(self.other_clicks[-_MAX_CLICKS:]))
        text = "\n".join(lines)
        if len(text) > self.max_chars:
            text = text[: self.max_chars - 3] + "..."
        return text

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        text = self.build_ledger_text()
        if text is None:
            return ViewPatch(changed=False)
        return ViewPatch(append_instructions=text, changed=True)

    # -- neutral hooks (W1/rewrite scope untouched by design) ---------------
    def after_proposal(self, action, view: PublicView, api: RuntimeAPI):
        from rsi.harness.component import ProposalEffect
        return ProposalEffect(action=None)

    def before_finish(self, action, view: PublicView, api: RuntimeAPI):
        from rsi.harness.component import FinishEffect
        return FinishEffect(block=False)
