"""Turn labelled OCR words into a structured Invoice with per-field confidence.

Shared by the fine-tuned model (labels from the network) and the oracle check (labels from alignment).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal

from invoiceguard.extraction.labels import HEADER_FIELDS, ITEM_FIELDS
from invoiceguard.extraction.normalize import normalize_gstin, normalize_invoice_number, parse_amount, parse_date
from invoiceguard.schemas import Invoice, LineItem


@dataclass
class LabeledWord:
    text: str
    box: tuple[float, float, float, float]
    label: str
    prob: float = 1.0  # model probability of the label
    ocr_score: float = 1.0  # OCR recognition score of the text (1.0 for PDF text layers)


def _centers(words: list[LabeledWord], skew: float):
    """Word centres rotated by -skew so that text lines become horizontal."""
    c, s = math.cos(skew), math.sin(skew)
    out = []
    for w in words:
        x, y = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
        out.append((c * x + s * y, -s * x + c * y, w.box[3] - w.box[1]))
    return out


def _spans(words: list[LabeledWord], skew: float) -> list[list[LabeledWord]]:
    """Group words of one label into spans: same text line and close horizontally."""
    if not words:
        return []
    pts = _centers(words, skew)
    order = sorted(range(len(words)), key=lambda i: (round(pts[i][1] / max(pts[i][2], 1)), pts[i][0]))
    spans: list[list[int]] = []
    for i in order:
        x, y, h = pts[i]
        if spans:
            j = spans[-1][-1]
            xj, yj, hj = pts[j]
            right_edge = words[j].box[2]
            if abs(y - yj) < 0.6 * max(h, hj) and words[i].box[0] - right_edge < 3 * max(h, hj):
                spans[-1].append(i)
                continue
        spans.append([i])
    return [[words[i] for i in sorted(sp, key=lambda k: pts[k][0])] for sp in spans]


def _rows(words: list[LabeledWord], skew: float) -> list[list[LabeledWord]]:
    if not words:
        return []
    pts = _centers(words, skew)
    heights = sorted(p[2] for p in pts)
    h = heights[len(heights) // 2] or 10
    order = sorted(range(len(words)), key=lambda i: pts[i][1])
    rows: list[list[int]] = [[order[0]]]
    for i in order[1:]:
        row_y = sum(pts[k][1] for k in rows[-1]) / len(rows[-1])
        if pts[i][1] - row_y > 0.6 * h:
            rows.append([i])
        else:
            rows[-1].append(i)
    return [[words[i] for i in sorted(r, key=lambda k: pts[k][0])] for r in rows]


def _text(span: list[LabeledWord]) -> str:
    return " ".join(w.text for w in span)


def _conf(span: list[LabeledWord]) -> float:
    """Mean label probability: used to pick the most likely span for a field."""
    return round(sum(w.prob for w in span) / len(span), 4)


def _field_conf(span: list[LabeledWord]) -> float:
    """Reported confidence: the weakest word, counting both the label (model) and the text (OCR).
    The model can be sure a word is the invoice number while OCR misread one of its characters."""
    return round(min(w.prob * w.ocr_score for w in span), 4)


def _numbers(cell: list[LabeledWord]) -> list[Decimal]:
    """The separate numbers in one table cell, left to right: "124.17 1,241.70" is two numbers, "1 234.50" is one."""
    groups: list[list[LabeledWord]] = []
    for w in cell:
        last = groups[-1][-1] if groups else None
        if last and not re.search(r"\.\d\d$", last.text) and w.box[0] - last.box[2] < 1.5 * (w.box[3] - w.box[1]):
            groups[-1].append(w)
        else:
            groups.append([w])
    return [v for g in groups if (v := parse_amount(_text(g))) is not None]


def assemble(words: list[LabeledWord], skew: float = 0.0) -> Invoice:
    inv = Invoice()
    conf: dict[str, float] = {}

    for label, field in HEADER_FIELDS.items():
        spans = _spans([w for w in words if w.label == label], skew)
        best = None
        for sp in sorted(spans, key=_conf, reverse=True):  # most confident span that parses
            text = _text(sp)
            if field in ("vendor_gstin", "buyer_gstin"):
                value, repaired = normalize_gstin(text)
                if repaired:
                    inv.repaired_fields.append(field)
            elif field == "invoice_date":
                value = parse_date(text)
            elif field == "invoice_number":
                value = normalize_invoice_number(text)
            elif field == "vendor_name":
                value = text.strip(" ,:")
            else:
                value = parse_amount(text)
            if value not in (None, ""):
                best = (value, _field_conf(sp))
                break
        if best:
            setattr(inv, field, best[0])
            conf[field] = best[1]

    item_words = [w for w in words if w.label in ITEM_FIELDS]
    for row in _rows(item_words, skew):
        cells: dict[str, list[LabeledWord]] = {}
        for w in row:
            cells.setdefault(ITEM_FIELDS[w.label], []).append(w)
        if "amount" not in cells and "description" not in cells:
            continue
        qty, rate, amount = (_numbers(cells.get(f, [])) for f in ("quantity", "unit_price", "amount"))
        if len(rate) > 1 and not amount:  # two prices and no amount: the right-hand one is the amount
            rate, amount = rate[:1], rate[1:]
        item = LineItem(
            description=_text(cells["description"]) if "description" in cells else None,
            hsn_sac="".join(w.text for w in cells["hsn_sac"]) if "hsn_sac" in cells else None,
            quantity=qty[0] if qty else None,
            unit_price=rate[0] if rate else None,
            amount=amount[-1] if amount else None,
        )
        conf[f"line_items[{len(inv.line_items)}]"] = min(_field_conf(c) for c in cells.values())
        inv.line_items.append(item)

    inv.confidence = conf
    return inv
