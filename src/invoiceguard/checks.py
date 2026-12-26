"""Which checks ran on an invoice and how each one ended, for the "8 of 9 passed" summary.

The validators report only problems. This module adds the checks that ran and found nothing, and leaves out the ones that
could not run (no QR code on the page, no GSTIN read, no price history yet), so a check is never counted as passed
when nothing was compared.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from invoiceguard.schemas import Invoice
from invoiceguard.validation.gstin import is_valid_gstin

PASSED, WARNING, FAILED, SKIPPED = "passed", "warning", "failed", "skipped"


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # passed | warning | failed | skipped
    detail: str = ""  # what was found, or why the check did not run


def summarize(inv: Invoice, result: dict) -> list[Check]:
    """`result` is the stored audit result. Its "ran" list names the checks that depend on more than the invoice
    itself (price history, company GSTIN, several pages); results stored before that list existed count as not run."""
    left = list(result.get("issues") or [])
    ran = set(result.get("ran") or [])
    items = inv.line_items
    taxes = any(v for v in (inv.cgst, inv.sgst, inv.igst))
    both_gstins = all(v and is_valid_gstin(v) for v in (inv.vendor_gstin, inv.buyer_gstin))
    # What find_duplicates needs before it can match two invoices.
    comparable = bool(inv.vendor_gstin or inv.vendor_name) and sum(
        v not in (None, "") for v in (inv.invoice_number, inv.invoice_date, inv.grand_total)) >= 2

    def take(codes: set[str], field: str | None = None) -> list[dict]:
        mine = [i for i in left if i.get("code") in codes and (field is None or i.get("field") == field)]
        for i in mine:
            left.remove(i)
        return mine

    def check(name: str, did_run: bool, why_not: str, codes: set[str], field: str | None = None) -> Check:
        found = take(codes, field)
        if found:  # a reported problem proves that the check ran
            failed = any(i.get("severity") == "error" for i in found)
            return Check(name, FAILED if failed else WARNING, "; ".join(str(i.get("message", "")) for i in found))
        return Check(name, PASSED) if did_run else Check(name, SKIPPED, why_not)

    gstin_codes = {"INVALID_GSTIN", "OCR_REPAIRED"}
    out = [
        check("Required fields found", True, "", {"MISSING_FIELD"}),
        check("Supplier GSTIN is valid", bool(inv.vendor_gstin), "No supplier GSTIN was read", gstin_codes, "vendor_gstin"),
        check("Buyer GSTIN is valid", bool(inv.buyer_gstin), "No buyer GSTIN was read", gstin_codes, "buyer_gstin"),
        check("Quantity x rate = amount", any(None not in (i.quantity, i.unit_price, i.amount) for i in items),
              "No line has a quantity, a rate and an amount", {"LINE_MISMATCH"}),
        check("Lines add up to the taxable value",
              bool(items) and all(i.amount is not None for i in items) and inv.taxable_value is not None,
              "A line amount or the taxable value is missing", {"TAXABLE_MISMATCH"}),
        check("CGST, SGST and IGST fit together", taxes, "No tax amount was read", {"GST_TYPE_CONFLICT", "CGST_SGST_UNEQUAL"}),
        check("Right GST type for the two states", taxes and both_gstins, "Needs a tax amount and two valid GSTINs",
              {"WRONG_GST_TYPE"}),
        check("Total adds up", inv.taxable_value is not None and inv.grand_total is not None,
              "The taxable value or the total is missing", {"TOTAL_MISMATCH"}),
        check("Same values in the e-invoice QR", result.get("qr_status") == "decoded", "No e-invoice QR code was read",
              {"QR_MISMATCH"}),
        check("Not a duplicate", comparable, "Needs the supplier and two of these: invoice number, date, total",
              {"DUPLICATE", "POSSIBLE_DUPLICATE"}),
        check("Usual price for this supplier", "prices" in ran, "Needs at least 3 earlier approved prices for the item",
              {"PRICE_ANOMALY"}),
        check("Billed to your company", "buyer" in ran, "Needs your company GSTIN (Settings) and a buyer GSTIN",
              {"NOT_ADDRESSED_TO_US"}),
        check("All pages belong to one invoice", "pages" in ran, "Checked at upload, for files with several pages",
              {"PAGES_DISAGREE"}),
    ]
    # A problem with a code that is not listed above must never disappear from the count.
    out += [Check(str(i.get("code", "Other check")).replace("_", " ").capitalize(),
                  FAILED if i.get("severity") == "error" else WARNING, str(i.get("message", ""))) for i in left]
    return out


def counts(checks: list[Check]) -> dict[str, int]:
    c = Counter(x.status for x in checks)
    return {s: c[s] for s in (PASSED, WARNING, FAILED, SKIPPED)} | {"ran": c[PASSED] + c[WARNING] + c[FAILED]}
