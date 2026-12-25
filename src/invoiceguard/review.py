"""Which fields of an extracted invoice a person must check.

A header field goes to review when
  - its confidence is below the threshold for that field (thresholds are chosen on validation data by
    scripts/evaluate.py and saved next to the model), unless the e-invoice QR confirms the value,
  - it is required but missing, or
  - a check points at it. A failed arithmetic check flags every amount it involves, because the check
    cannot tell which of the numbers was misread.
The API, the UI and the evaluation all use this one function, so the reported routing numbers are
what the product does.
"""

from __future__ import annotations

import json
from pathlib import Path

from invoiceguard.schemas import HEADER_FIELD_NAMES, Invoice, Issue

REQUIRED = ("vendor_gstin", "invoice_number", "invoice_date", "grand_total")
AMOUNTS = ("taxable_value", "cgst", "sgst", "igst", "grand_total")
EXPAND = {
    "TOTAL_MISMATCH": AMOUNTS,
    "TAXABLE_MISMATCH": ("taxable_value",),
    "GST_TYPE_CONFLICT": ("cgst", "sgst", "igst"),
    "CGST_SGST_UNEQUAL": ("cgst", "sgst"),
    "WRONG_GST_TYPE": ("vendor_gstin", "buyer_gstin", "cgst", "sgst", "igst"),
}
NOT_A_FIELD_PROBLEM = {"DUPLICATE", "POSSIBLE_DUPLICATE"}
DEFAULT_THRESHOLD = 0.9


class Thresholds:
    """Per-field confidence thresholds with a default for fields that have none."""

    def __init__(self, per_field: dict[str, float] | None = None, default: float = DEFAULT_THRESHOLD):
        self.per_field = dict(per_field or {})
        self.default = default

    def __getitem__(self, field: str) -> float:
        return self.per_field.get(field, self.default)

    @classmethod
    def load(cls, path: str | Path) -> Thresholds:
        path = Path(path)
        if not path.exists():
            return cls()
        cfg = json.loads(path.read_text())
        if "per_field" in cfg:
            return cls(cfg["per_field"], cfg.get("default", DEFAULT_THRESHOLD))
        return cls(default=cfg.get("threshold", DEFAULT_THRESHOLD))  # older single-threshold file

    def to_json(self, **extra) -> str:
        return json.dumps({"per_field": self.per_field, "default": self.default, **extra}, indent=2)


def choose_threshold(pairs: list[tuple[float, bool]], target: float = 0.995) -> float:
    """Lowest threshold whose accepted values (confidence >= threshold) reach the target accuracy."""
    pairs = sorted(pairs, key=lambda x: -x[0])
    best, correct = 1.0, 0
    for k, (c, ok) in enumerate(pairs, start=1):
        correct += ok
        if correct / k >= target:
            best = c
    return float(best)


def choose_thresholds(pairs_by_field: dict[str, list[tuple[float, bool]]], target: float = 0.995,
                      min_count: int = 30) -> Thresholds:
    """One threshold per field; fields with fewer than min_count validation values use the global one."""
    everything = [p for pairs in pairs_by_field.values() for p in pairs]
    default = choose_threshold(everything, target)
    per_field = {f: choose_threshold(p, target) for f, p in pairs_by_field.items() if len(p) >= min_count}
    return Thresholds(per_field, default)


def review_fields(inv: Invoice, issues: list[Issue], thresholds: Thresholds, confirmed: set[str] = frozenset()) -> list[str]:
    fields = {f for f in HEADER_FIELD_NAMES
              if f in inv.confidence and f not in confirmed and inv.confidence[f] < thresholds[f]}
    fields |= {f for f in REQUIRED if getattr(inv, f) in (None, "")}
    for i in issues:
        if i.code in NOT_A_FIELD_PROBLEM:
            continue
        if i.field:
            fields.add(i.field)
        fields |= {f for f in EXPAND.get(i.code, ()) if getattr(inv, f) is not None}
    return sorted(fields)
