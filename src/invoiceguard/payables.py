"""Accounts payable: what is owed to each supplier, what is overdue, and monthly GST input-tax totals.

Only approved invoices are payable. Pending invoices are reported separately as "awaiting review" and
rejected invoices are ignored. Amounts are summed as Decimal.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

ZERO = Decimal("0")
AGING_BUCKETS = ["Not yet due", "1-30 days overdue", "31-60 days overdue", "Over 60 days overdue"]


@dataclass
class PayableInvoice:
    invoice_id: int
    supplier: str
    supplier_gstin: str | None
    invoice_number: str | None
    invoice_date: date | None
    due_date: date | None
    amount: Decimal
    payment_status: str
    paid_on: date | None
    payment_mode: str | None
    payment_ref: str | None

    def days_overdue(self, today: date) -> int:
        if self.payment_status == "paid" or self.due_date is None:
            return 0
        return max(0, (today - self.due_date).days)

    def is_overdue(self, today: date) -> bool:
        return self.days_overdue(today) > 0


@dataclass
class SupplierSummary:
    supplier: str
    supplier_gstin: str | None
    approved_total: Decimal = ZERO
    paid_total: Decimal = ZERO
    unpaid_total: Decimal = ZERO
    overdue_total: Decimal = ZERO
    unpaid_count: int = 0
    overdue_count: int = 0
    awaiting_review_total: Decimal = ZERO
    awaiting_review_count: int = 0
    next_due: date | None = None
    invoices: list[PayableInvoice] = field(default_factory=list)


def _d(v: str | None) -> date | None:
    return date.fromisoformat(v) if v else None


def _norm_name(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def supplier_keys(rows: list[dict]) -> dict[int, str]:
    """Supplier group of every invoice id: its GSTIN. An invoice whose GSTIN was not read joins the group of the
    GSTIN that its supplier name belongs to, when the name belongs to exactly one GSTIN; otherwise it is grouped by name.
    Rejected invoices are not used to link names to GSTINs (their GSTIN may be the reason they were rejected)."""
    gstins_of_name: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        inv = r["invoice"]
        if r["status"] != "rejected" and inv.vendor_gstin and _norm_name(inv.vendor_name):
            gstins_of_name[_norm_name(inv.vendor_name)].add(inv.vendor_gstin.upper())
    keys = {}
    for r in rows:
        inv = r["invoice"]
        if inv.vendor_gstin:
            keys[r["id"]] = inv.vendor_gstin.upper()
            continue
        name = _norm_name(inv.vendor_name)
        linked = gstins_of_name.get(name, set())
        keys[r["id"]] = next(iter(linked)) if len(linked) == 1 else (f"name:{name}" if name else "unknown")
    return keys


def _new_summary(key: str, name: str | None) -> SupplierSummary:
    gstin = None if key == "unknown" or key.startswith("name:") else key
    return SupplierSummary(name or gstin or "Unknown supplier", gstin)


def payable_invoices(rows: list[dict]) -> list[PayableInvoice]:
    """Approved invoices from Store.list(), as payables."""
    out = []
    for r in rows:
        if r["status"] != "approved":
            continue
        inv = r["invoice"]
        out.append(PayableInvoice(
            invoice_id=r["id"], supplier=inv.vendor_name or inv.vendor_gstin or "Unknown supplier",
            supplier_gstin=inv.vendor_gstin, invoice_number=inv.invoice_number, invoice_date=inv.invoice_date,
            due_date=_d(r.get("due_date")), amount=inv.grand_total or ZERO,
            payment_status=r.get("payment_status") or "unpaid", paid_on=_d(r.get("paid_on")),
            payment_mode=r.get("payment_mode"), payment_ref=r.get("payment_ref")))
    return out


def supplier_summaries(rows: list[dict], today: date) -> list[SupplierSummary]:
    """One summary per supplier (see supplier_keys), largest unpaid amount first."""
    keys = supplier_keys(rows)
    names: dict[str, str] = {}  # first supplier name seen in each group
    for r in rows:
        if r["invoice"].vendor_name:
            names.setdefault(keys[r["id"]], r["invoice"].vendor_name)
    by: dict[str, SupplierSummary] = {}
    for p in payable_invoices(rows):
        k = keys[p.invoice_id]
        s = by.setdefault(k, _new_summary(k, names.get(k)))
        s.invoices.append(p)
        s.approved_total += p.amount
        if p.payment_status == "paid":
            s.paid_total += p.amount
            continue
        s.unpaid_total += p.amount
        s.unpaid_count += 1
        if p.is_overdue(today):
            s.overdue_total += p.amount
            s.overdue_count += 1
        if p.due_date and (s.next_due is None or p.due_date < s.next_due):
            s.next_due = p.due_date
    for r in rows:  # awaiting review: pending invoices, shown but not counted as payable
        if r["status"] != "pending":
            continue
        inv = r["invoice"]
        k = keys[r["id"]]
        s = by.setdefault(k, _new_summary(k, names.get(k)))
        s.awaiting_review_total += inv.grand_total or ZERO
        s.awaiting_review_count += 1
    return sorted(by.values(), key=lambda s: (-s.unpaid_total, -s.awaiting_review_total, s.supplier.lower()))


def totals(rows: list[dict], today: date) -> dict:
    """Headline figures for the dashboard."""
    pays = payable_invoices(rows)
    unpaid = [p for p in pays if p.payment_status != "paid"]
    month_start = today.replace(day=1)
    return {
        "unpaid_total": sum((p.amount for p in unpaid), ZERO),
        "unpaid_count": len(unpaid),
        "overdue_total": sum((p.amount for p in unpaid if p.is_overdue(today)), ZERO),
        "overdue_count": sum(p.is_overdue(today) for p in unpaid),
        "due_7_days_total": sum((p.amount for p in unpaid if p.due_date and 0 <= (p.due_date - today).days <= 7), ZERO),
        "paid_this_month_total": sum((p.amount for p in pays if p.paid_on and p.paid_on >= month_start), ZERO),
        "pending_review_count": sum(r["status"] == "pending" for r in rows),
        "approved_count": len(pays),
    }


def aging(rows: list[dict], today: date) -> dict[str, Decimal]:
    """Unpaid amounts by how late they are."""
    out = {b: ZERO for b in AGING_BUCKETS}
    for p in payable_invoices(rows):
        if p.payment_status == "paid":
            continue
        d = p.days_overdue(today)
        bucket = AGING_BUCKETS[0] if d == 0 else AGING_BUCKETS[1] if d <= 30 else AGING_BUCKETS[2] if d <= 60 else AGING_BUCKETS[3]
        out[bucket] += p.amount
    return out


def gst_summary(rows: list[dict]) -> list[dict]:
    """Input tax on approved invoices by invoice month (for matching against GSTR-2B and filing GSTR-3B)."""
    months: dict[str, dict] = defaultdict(lambda: {"invoices": 0, "taxable_value": ZERO, "cgst": ZERO, "sgst": ZERO,
                                                   "igst": ZERO, "grand_total": ZERO})
    for r in rows:
        if r["status"] != "approved":
            continue
        inv = r["invoice"]
        m = months[inv.invoice_date.strftime("%Y-%m") if inv.invoice_date else "No date"]
        m["invoices"] += 1
        for f in ("taxable_value", "cgst", "sgst", "igst", "grand_total"):
            m[f] += getattr(inv, f) or ZERO
    out = []
    for month in sorted(months, key=lambda k: (k == "No date", k)):
        m = months[month]
        out.append({"month": month, **m, "total_tax": m["cgst"] + m["sgst"] + m["igst"]})
    return out
