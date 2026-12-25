"""Baseline extractor: OCR + keyword rules and regular expressions.

Keywords were written from the training layouts (T1–T5) only, so the held-out layout T6 tests
how rules cope with wording they were not written for. This is the baseline the model must beat.
"""

from __future__ import annotations

import re

from invoiceguard.extraction.assemble import LabeledWord, _rows
from invoiceguard.extraction.normalize import compact, normalize_gstin, normalize_invoice_number, parse_amount, parse_date
from invoiceguard.schemas import Invoice, LineItem

_MONEY = re.compile(r"^\(?(Rs\.?)?\d[\d,]*\.\d{2}\)?$")
_GSTIN_TOKEN = re.compile(r"[0-9A-Z]{15}")
_BUYER_CONTEXT = ("billto", "billedto", "party", "recipient", "m/s", "shippedto")
_TITLE = ("taxinvoice", "gstinvoice", "invoice", "billedto", "billto")

_AMOUNT_KEYS = {
    "taxable_value": ["taxablevalue", "taxableamt", "subtotal", "totaltaxable"],
    "cgst": ["cgst"], "sgst": ["sgst"], "igst": ["igst"],
    "grand_total": ["grandtotal", "totalamount", "netamount", "invoicetotal", "payable"],
}
_NUMBER_KEYS = ["invoiceno", "invoicenumber", "invoice#", "billno", "inv.no", "invno"]
_DATE_KEYS = ["invoicedate", "inv.date", "invdate", "dated", "date"]


def _lines(words, skew):
    lw = [LabeledWord(w.text, w.box, "O") for w in words]
    return [[w.text for w in row] for row in _rows(lw, skew)]


def _ck(s: str) -> str:
    return re.sub(r"[^0-9a-z#]", "", s.lower())


def _after_key(tokens: list[str], keys: list[str]) -> list[str] | None:
    """Tokens that follow the first keyword match on a line (matching on compacted text),
    without punctuation-only tokens such as ':'."""
    joined, ckeys = "", [_ck(k) for k in keys]
    for i, t in enumerate(tokens):
        joined += _ck(t)
        if any(joined.endswith(k) for k in ckeys):
            return [x for x in tokens[i + 1:] if re.search(r"[0-9A-Za-z]", x)]
    return None


def extract_rules(words, skew: float = 0.0) -> Invoice:
    lines = _lines(words, skew)
    inv = Invoice()

    # Vendor name: first line that is not a title or a buyer heading
    for toks in lines[:4]:
        c = compact(" ".join(toks))
        if c and not any(c.startswith(t) for t in _TITLE) and not re.fullmatch(r"[\d\W]+", c):
            inv.vendor_name = " ".join(toks)
            break

    # GSTINs with buyer/vendor context
    vendor, buyer = [], []
    for li, toks in enumerate(lines):
        for t in toks:
            g, _ = normalize_gstin(t)
            if g and _GSTIN_TOKEN.fullmatch(g):
                ctx = compact(" ".join(" ".join(x) for x in lines[max(0, li - 4):li + 1]))
                (buyer if any(k.replace("/", "") in ctx.replace("/", "") for k in _BUYER_CONTEXT) else vendor).append(g)
    inv.vendor_gstin = vendor[0] if vendor else (buyer[1] if len(buyer) > 1 else None)
    inv.buyer_gstin = buyer[0] if buyer else (vendor[1] if len(vendor) > 1 else None)

    for li, toks in enumerate(lines):
        c = compact(" ".join(toks))
        # Invoice number: value after the key on the same line, or on the next line
        if inv.invoice_number is None:
            rest = _after_key(toks, _NUMBER_KEYS)
            if rest is not None:
                val = rest[0] if rest else (lines[li + 1][0] if li + 1 < len(lines) and lines[li + 1] else None)
                if val and not _after_key([val], _DATE_KEYS):
                    inv.invoice_number = normalize_invoice_number(val)
        if inv.invoice_date is None and "duedate" not in c:
            rest = _after_key(toks, _DATE_KEYS)
            if rest is not None:
                cands = [rest[:k] for k in (1, 2, 3)] + ([lines[li + 1][:3]] if li + 1 < len(lines) else [])
                for cand in cands:
                    d = parse_date(" ".join(cand))
                    if d:
                        inv.invoice_date = d
                        break
        for field, keys in _AMOUNT_KEYS.items():
            if getattr(inv, field) is None and any(k in c for k in keys):
                money = [t for t in toks if _MONEY.match(t)]
                if money:
                    setattr(inv, field, parse_amount(money[-1]))

    # Line items: rows between the table header and the first totals line
    start = next((i for i, t in enumerate(lines) if "hsn" in compact(" ".join(t))
                  and any(k in compact(" ".join(t)) for k in ("qty", "quantity"))), None)
    if start is not None:
        for toks in lines[start + 1:]:
            c = compact(" ".join(toks))
            if any(k in c for keys in _AMOUNT_KEYS.values() for k in keys):
                break
            money = [i for i, t in enumerate(toks) if _MONEY.match(t)]
            if len(money) < 2:
                continue
            rate_i, amt_i = money[-2], money[-1]
            hsn = next((t for t in toks if re.fullmatch(r"\d{4,8}", t)), None)
            qty = next((t for t in toks[:rate_i][::-1] if re.fullmatch(r"\d{1,3}", t)), None)
            desc = [t for t in toks if t not in (hsn, qty) and not _MONEY.match(t) and not re.fullmatch(r"\d{1,2}", t)]
            inv.line_items.append(LineItem(description=" ".join(desc) or None, hsn_sac=hsn,
                                           quantity=parse_amount(qty) if qty else None,
                                           unit_price=parse_amount(toks[rate_i]), amount=parse_amount(toks[amt_i])))
    return inv
