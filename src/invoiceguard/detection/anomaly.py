"""Unusual-price detection against each vendor's own price history.

Two detectors, compared in scripts/evaluate.py:
  RobustPriceRule      median / MAD robust z-score per vendor + item (needs >= 3 earlier prices)
  IsolationForestPrice IsolationForest on the log ratio of each unit price to its vendor-item median
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from statistics import median

from rapidfuzz import fuzz

from invoiceguard.extraction.normalize import compact
from invoiceguard.schemas import LineItem


@dataclass
class PriceAnomaly:
    line_index: int
    description: str | None
    unit_price: Decimal
    typical_price: float
    ratio: float
    reason: str


@dataclass
class PriceHistory:
    """Unit prices seen so far, keyed by vendor and a fuzzy-matched item key."""

    prices: dict[tuple[str, str], list[float]] = field(default_factory=dict)

    def item_key(self, vendor: str, item: LineItem) -> str | None:
        desc = compact(item.description)
        if not desc and not item.hsn_sac:
            return None
        best, best_score = None, 0.0
        for v, k in self.prices:
            if v != vendor:
                continue
            s = fuzz.ratio(desc, k.split("|")[0])
            if s > best_score:
                best, best_score = k, s
        if best is not None and best_score >= 85:
            return best
        return f"{desc}|{item.hsn_sac or ''}"

    def history(self, vendor: str, item: LineItem) -> list[float]:
        key = self.item_key(vendor, item)
        return self.prices.get((vendor, key), []) if key else []

    def add(self, vendor: str, items: list[LineItem]) -> None:
        for it in items:
            key = self.item_key(vendor, it)
            if key and it.unit_price is not None and it.unit_price > 0:
                self.prices.setdefault((vendor, key), []).append(float(it.unit_price))


def vendor_key(gstin: str | None, name: str | None) -> str:
    return gstin if gstin and len(gstin) == 15 else compact(name)


class RobustPriceRule:
    def __init__(self, min_history: int = 3, z_threshold: float = 3.5, min_ratio_change: float = 0.25):
        self.min_history = min_history
        self.z_threshold = z_threshold
        self.min_ratio_change = min_ratio_change

    def can_check(self, hist: PriceHistory, vendor: str, items: list[LineItem]) -> bool:
        """True if at least one line has enough earlier prices to compare with."""
        return any(it.unit_price is not None and it.unit_price > 0 and len(hist.history(vendor, it)) >= self.min_history
                   for it in items)

    def check(self, hist: PriceHistory, vendor: str, items: list[LineItem]) -> list[PriceAnomaly]:
        out = []
        for i, it in enumerate(items):
            if it.unit_price is None or it.unit_price <= 0:
                continue
            past = hist.history(vendor, it)
            if len(past) < self.min_history:
                continue
            med = median(past)
            mad = median(abs(p - med) for p in past)
            mad = max(mad, 0.02 * med)  # prices drift a few percent; avoid division by ~0
            x = float(it.unit_price)
            z = 0.6745 * (x - med) / mad
            ratio = x / med
            if abs(z) > self.z_threshold and abs(ratio - 1) > self.min_ratio_change:
                out.append(PriceAnomaly(i, it.description, it.unit_price, round(med, 2), round(ratio, 2),
                                        f"unit price is {ratio:.2f}x the usual {med:,.2f} ({len(past)} earlier invoices)"))
        return out


class IsolationForestPrice:
    """Scores each line by how isolated its log price ratio (to the vendor-item median) is among all
    past lines. Note: IsolationForest does not extrapolate, so a point far outside the training range
    scores like the most extreme training points; scripts/evaluate.py measures what that costs."""

    def __init__(self, contamination: float = 0.03, min_history: int = 3, random_state: int = 0):
        self.contamination = contamination
        self.min_history = min_history
        self.random_state = random_state
        self.rows: list[list[float]] = []
        self.model = None

    @staticmethod
    def _features(ratio: float) -> list[float]:
        return [math.log(max(ratio, 1e-6))]

    def fit(self, hist: PriceHistory) -> None:
        from sklearn.ensemble import IsolationForest

        rows = []
        for prices in hist.prices.values():
            if len(prices) < self.min_history:
                continue
            med = median(prices)
            rows += [self._features(p / med) for p in prices]
        self.rows = rows
        self.model = IsolationForest(contamination=self.contamination, random_state=self.random_state).fit(rows) if len(rows) >= 20 else None

    def check(self, hist: PriceHistory, vendor: str, items: list[LineItem]) -> list[PriceAnomaly]:
        if self.model is None:
            return []
        out = []
        for i, it in enumerate(items):
            if it.unit_price is None or it.unit_price <= 0:
                continue
            past = hist.history(vendor, it)
            if len(past) < self.min_history:
                continue
            med = median(past)
            ratio = float(it.unit_price) / med
            if self.model.predict([self._features(ratio)])[0] == -1:
                out.append(PriceAnomaly(i, it.description, it.unit_price, round(med, 2), round(ratio, 2),
                                        f"IsolationForest outlier: {ratio:.2f}x the usual price"))
        return out
