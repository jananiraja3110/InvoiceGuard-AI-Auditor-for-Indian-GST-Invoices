"""GSTIN format and checksum validation.

A GSTIN has 15 characters:
  2 digits  state code
  10 chars  PAN of the business
  1 char    entity number for the same PAN
  1 char    'Z' by default
  1 char    checksum (mod-36)
"""

from __future__ import annotations

import re

_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def gstin_checksum(first14: str) -> str:
    """Return the expected checksum character for the first 14 characters of a GSTIN."""
    total = 0
    for i, ch in enumerate(first14):
        product = _CHARSET.index(ch) * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return _CHARSET[(36 - total % 36) % 36]


def is_valid_gstin(gstin: str | None) -> bool:
    if not gstin:
        return False
    gstin = gstin.strip().upper()
    if not _GSTIN_RE.match(gstin):
        return False
    state = int(gstin[:2])
    if not (1 <= state <= 38 or state == 97 or state == 99):
        return False
    return gstin_checksum(gstin[:14]) == gstin[14]
