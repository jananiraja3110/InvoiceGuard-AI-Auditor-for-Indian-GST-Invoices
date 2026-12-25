"""Data models shared by extraction, validation, API and UI."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str | None = None
    hsn_sac: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    amount: Decimal | None = None  # taxable value of this line as printed


class Invoice(BaseModel):
    vendor_name: str | None = None
    vendor_gstin: str | None = None
    buyer_gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: date | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    taxable_value: Decimal | None = None
    cgst: Decimal | None = None  # None = not printed on the invoice
    sgst: Decimal | None = None
    igst: Decimal | None = None
    grand_total: Decimal | None = None
    # Per-field confidence from the extractor, 0.0–1.0. Used to route fields to human review.
    confidence: dict[str, float] = Field(default_factory=dict)
    # Fields whose OCR text was corrected using the GSTIN format/checksum (shown to the reviewer).
    repaired_fields: list[str] = Field(default_factory=list)


HEADER_FIELD_NAMES = ["vendor_name", "vendor_gstin", "buyer_gstin", "invoice_number", "invoice_date",
                      "taxable_value", "cgst", "sgst", "igst", "grand_total"]


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class Issue(BaseModel):
    code: str
    message: str
    severity: Severity
    field: str | None = None
