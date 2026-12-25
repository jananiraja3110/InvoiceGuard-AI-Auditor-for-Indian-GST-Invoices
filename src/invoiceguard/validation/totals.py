"""Arithmetic and GST-logic checks on an extracted invoice."""

from __future__ import annotations

from decimal import Decimal

from invoiceguard.schemas import Invoice, Issue, Severity
from invoiceguard.validation.gstin import is_valid_gstin

# Invoices are often rounded to the nearest rupee.
TOLERANCE = Decimal("1.00")
ZERO = Decimal("0")


def _close(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= TOLERANCE


def validate_invoice(inv: Invoice) -> list[Issue]:
    issues: list[Issue] = []
    cgst, sgst, igst = inv.cgst or ZERO, inv.sgst or ZERO, inv.igst or ZERO

    # GSTINs
    for field in ("vendor_gstin", "buyer_gstin"):
        value = getattr(inv, field)
        if value and not is_valid_gstin(value):
            issues.append(Issue(code="INVALID_GSTIN", field=field, severity=Severity.ERROR,
                                message=f"{field} '{value}' fails format or checksum"))
    for field in inv.repaired_fields:
        issues.append(Issue(code="OCR_REPAIRED", field=field, severity=Severity.WARNING,
                            message=f"{field} was corrected from OCR look-alike characters using the GSTIN checksum; please verify"))
    for field in ("vendor_gstin", "invoice_number", "invoice_date", "grand_total"):
        if getattr(inv, field) in (None, ""):
            issues.append(Issue(code="MISSING_FIELD", field=field, severity=Severity.WARNING,
                                message=f"{field} not found"))

    # Line items: quantity * unit_price == amount
    for i, item in enumerate(inv.line_items):
        if item.quantity is not None and item.unit_price is not None and item.amount is not None:
            if not _close(item.quantity * item.unit_price, item.amount):
                issues.append(Issue(code="LINE_MISMATCH", field=f"line_items[{i}]", severity=Severity.ERROR,
                                    message=f"{item.quantity} x {item.unit_price} != {item.amount}"))

    # Sum of lines == taxable value
    amounts = [it.amount for it in inv.line_items]
    if amounts and all(a is not None for a in amounts) and inv.taxable_value is not None:
        line_sum = sum(amounts, ZERO)
        if not _close(line_sum, inv.taxable_value):
            issues.append(Issue(code="TAXABLE_MISMATCH", field="taxable_value", severity=Severity.ERROR,
                                message=f"Line items sum to {line_sum}, taxable value is {inv.taxable_value}"))

    # GST logic: intra-state uses CGST+SGST (equal), inter-state uses IGST — never both.
    if igst and (cgst or sgst):
        issues.append(Issue(code="GST_TYPE_CONFLICT", field="igst", severity=Severity.ERROR,
                            message="Invoice has both IGST and CGST/SGST"))
    if not _close(cgst, sgst):
        issues.append(Issue(code="CGST_SGST_UNEQUAL", field="cgst", severity=Severity.WARNING,
                            message=f"CGST {cgst} != SGST {sgst}"))
    if inv.vendor_gstin and inv.buyer_gstin and is_valid_gstin(inv.vendor_gstin) and is_valid_gstin(inv.buyer_gstin):
        same_state = inv.vendor_gstin[:2] == inv.buyer_gstin[:2]
        if same_state and igst:
            issues.append(Issue(code="WRONG_GST_TYPE", field="igst", severity=Severity.WARNING,
                                message="Same-state supply should use CGST+SGST, not IGST"))
        if not same_state and (cgst or sgst):
            issues.append(Issue(code="WRONG_GST_TYPE", field="cgst", severity=Severity.WARNING,
                                message="Inter-state supply should use IGST, not CGST+SGST"))

    # Grand total
    if inv.taxable_value is not None and inv.grand_total is not None:
        expected = inv.taxable_value + cgst + sgst + igst
        if not _close(expected, inv.grand_total):
            issues.append(Issue(code="TOTAL_MISMATCH", field="grand_total", severity=Severity.ERROR,
                                message=f"Expected {expected}, invoice says {inv.grand_total}"))

    return issues
