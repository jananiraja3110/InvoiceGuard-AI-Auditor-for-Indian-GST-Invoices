"""Parse and normalise field values read from OCR text."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from invoiceguard.validation.gstin import is_valid_gstin

_DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%d-%b-%Y", "%d %b %Y", "%d%b%Y", "%d/%m/%y",
                 "%d-%m-%y", "%d-%B-%Y", "%d %B %Y"]


# A run of letters with at least one letter that OCR does not confuse with a digit: "Nos", "PCS", "KGS", but not "OO".
_UNIT = re.compile(r"[A-Za-z]*[A-HJ-NP-RT-Za-kmnp-z][A-Za-z]*\.?")


def parse_amount(text: str | None) -> Decimal | None:
    if not text:
        return None
    s = text.replace("Rs.", "").replace("Rs", "").replace("₹", "").replace("INR", "")
    s = _UNIT.sub(" ", s)  # "10 Nos" is 10, not 100
    if re.search(r"\d\.\d\d\s+[^\s\d]*\d", s):  # "124.17 1,241.70" is two numbers, not one long number
        return None
    s = s.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5"})) if re.search(r"\d", s) else s
    s = re.sub(r"[^\d.\-]", "", s).rstrip("-")  # "500/-" is the usual way to end an amount in India
    if not re.search(r"\d", s):
        return None
    if s.count(".") > 1:  # "1.234.56" -> keep last dot as decimal point
        head, _, tail = s.rpartition(".")
        s = head.replace(".", "") + "." + tail
    try:
        return Decimal(s).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


# OCR often merges a label into its value ("Dated25Oct2026", "No.496") and reads "Oct" as "0ct".
_DATE_PREFIX = re.compile(r"^(?:dated|date|dt|on)[.:\-]*\s*", re.I)
_INVOICE_NO_PREFIX = re.compile(r"^(?:invoice|inv|bill)?(?:no|number)[.:#]+(?=[0-9a-z])", re.I)


def parse_date(text: str | None) -> date | None:
    if not text:
        return None
    s = _DATE_PREFIX.sub("", text.strip().strip(",:;"))
    s = re.sub(r"0ct", "Oct", re.sub(r"N0v", "Nov", s, flags=re.I), flags=re.I)
    candidates = {s, s.replace(" ", ""), re.sub(r"\s*([/\-.])\s*", r"\1", s)}
    for c in candidates:
        for fmt in _DATE_FORMATS:
            try:
                d = datetime.strptime(c, fmt).date()
                if 2000 <= d.year <= 2100:
                    return d
            except ValueError:
                continue
    return None


# Character confusions OCR makes, mapped by what the GSTIN position requires.
_TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6", "T": "7"})
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "7": "T"})
_LOOKALIKE = {"0": "O", "O": "0", "1": "I", "I": "1J", "J": "I", "5": "S", "S": "5", "8": "B", "B": "8", "2": "Z", "Z": "2"}
_DIGIT_POS = {0, 1, 7, 8, 9, 10}
_LETTER_POS = {2, 3, 4, 5, 6, 11}
_GSTIN_LIKE = re.compile(r"[0-9A-Z]{15}")


def normalize_gstin(text: str | None) -> tuple[str | None, bool]:
    """Return (gstin, repaired). Repairs OCR confusions only where the GSTIN format forces a
    character type, and only accepts the repair if the checksum then passes."""
    if not text:
        return None, False
    bracket = "]" in text  # a final "J" is often read as "]"
    s = re.sub(r"[^0-9A-Za-z]", "", text.replace("]", "J")).upper()
    m = _GSTIN_LIKE.search(s[-15:]) if len(s) >= 15 else None
    if not m:
        return (s or None), False
    s = m.group()
    if is_valid_gstin(s):
        return s, bracket
    fixed = list(s)
    for i, ch in enumerate(s):
        if i in _DIGIT_POS:
            fixed[i] = ch.translate(_TO_DIGIT)
        elif i in _LETTER_POS:
            fixed[i] = ch.translate(_TO_LETTER)
    if fixed[13] in "2":
        fixed[13] = "Z"
    cand = "".join(fixed)
    if cand != s and is_valid_gstin(cand):
        return cand, True
    # Positions 12 (entity code) and 14 (check character) may be a letter or a digit, so the format
    # cannot say which one OCR got wrong. Try a single look-alike swap and keep it only if the checksum passes.
    for i in (14, 12):
        for swap in _LOOKALIKE.get(cand[i], ""):
            trial = cand[:i] + swap + cand[i + 1:]
            if is_valid_gstin(trial):
                return trial, True
    return s, False


def normalize_invoice_number(text: str | None) -> str | None:
    if not text:
        return None
    s = _INVOICE_NO_PREFIX.sub("", re.sub(r"\s+", "", text)).strip(":.,;#")
    s = re.sub(r"(?<=[0-9A-Za-z])o(?=\d)", "0", s)  # "Bo736": a lowercase o right before a digit is a zero
    return s.upper() or None


def compact(text: str | None) -> str:
    """Comparison key for free text: lowercase, no whitespace or punctuation."""
    return re.sub(r"[^0-9a-z]", "", (text or "").lower())
