"""Combine per-page extractions of one multi-page invoice into a single Invoice.

Typical layout: page 1 carries the header (supplier, GSTINs, number, date) and the first line items,
later pages continue the item table, and the last page carries the totals.
  - identity fields: the first page that has a value
  - line items: all pages, in order
  - amounts: taken together from the last page that prints a grand total (so they stay consistent),
    otherwise each amount from the last page that has it
If pages disagree on an identity field the PDF may hold several invoices; that is reported, not guessed.
"""

from __future__ import annotations

from invoiceguard.schemas import Invoice, Issue, Severity

IDENTITY = ["vendor_name", "vendor_gstin", "buyer_gstin", "invoice_number", "invoice_date"]
AMOUNTS = ["taxable_value", "cgst", "sgst", "igst", "grand_total"]


def merge_pages(invs: list[Invoice]) -> tuple[Invoice, list[Issue]]:
    if len(invs) == 1:
        return invs[0], []
    out, conf, repaired, issues = Invoice(), {}, set(), []

    def take(field: str, src: Invoice):
        setattr(out, field, getattr(src, field))
        if field in src.confidence:
            conf[field] = src.confidence[field]
        if field in src.repaired_fields:
            repaired.add(field)

    for f in IDENTITY:
        values = [(k, inv) for k, inv in enumerate(invs) if getattr(inv, f) not in (None, "")]
        if values:
            take(f, values[0][1])
        distinct = {str(getattr(inv, f)) for _, inv in values}
        if f in ("invoice_number", "vendor_gstin") and len(distinct) > 1:
            issues.append(Issue(code="PAGES_DISAGREE", severity=Severity.WARNING, field=f,
                                message=f"Pages show different {f.replace('_', ' ')} values ({', '.join(sorted(distinct))}); "
                                        "the file may contain more than one invoice"))

    with_total = [inv for inv in invs if inv.grand_total is not None]
    if with_total:
        for f in AMOUNTS:
            take(f, with_total[-1])
    else:
        for f in AMOUNTS:
            having = [inv for inv in invs if getattr(inv, f) is not None]
            if having:
                take(f, having[-1])

    out.line_items = [it for inv in invs for it in inv.line_items]
    out.confidence, out.repaired_fields = conf, sorted(repaired)
    return out, issues
