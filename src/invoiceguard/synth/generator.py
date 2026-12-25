"""Generate synthetic GST invoices with gold labels, photo-style degradation and seeded errors."""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from invoiceguard.schemas import Invoice, LineItem
from invoiceguard.synth.catalog import Party, Vendor, corrupt_gstin, make_party, make_vendor
from invoiceguard.synth.degrade import degrade
from invoiceguard.synth.formatting import einvoice_qr_payload
from invoiceguard.synth.render import GenInvoice, GenItem, render

Q = Decimal("0.01")
QR_TEMPLATES = {"T1", "T2", "T4", "T5", "T6", "T7", "TR"}  # T3 is a small-shop bill without e-invoice QR
ERROR_TYPES =("wrong_total", "wrong_line", "bad_gstin", "price_anomaly")


def _fy(d: date) -> str:
    start = d.year if d.month >= 4 else d.year - 1
    return f"{start % 100:02d}-{(start + 1) % 100:02d}"


def make_invoice(rng: random.Random, vendor: Vendor, buyer: Party, when: date, *, qr_prob: float = 0.4,
                 errors: tuple[str, ...] = ()) -> GenInvoice:
    picks = rng.sample(vendor.catalog, k=min(rng.randint(1, 6), len(vendor.catalog)))
    items = []
    for desc, hsn, price in picks:
        rate = Decimal(str(price * rng.uniform(0.97, 1.03))).quantize(Q)
        qty = rng.choice([1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 20, 25, 50]) if price < 1000 else rng.randint(1, 5)
        items.append(GenItem(desc, hsn, qty, rate, (rate * qty).quantize(Q)))
    flags: list[str] = []

    if "price_anomaly" in errors:
        it = rng.choice(items)
        it.rate = (it.rate * Decimal(str(round(rng.uniform(1.8, 3.5), 2)))).quantize(Q)
        it.amount = (it.rate * it.qty).quantize(Q)
        flags.append("price_anomaly")

    taxable = sum((it.amount for it in items), Decimal("0"))
    if "wrong_line" in errors:  # a typo in one printed line amount; taxable stays the true sum
        it = rng.choice(items)
        it.amount = max(Decimal("1.00"), it.amount + Decimal(rng.choice([10, 50, 100, -100, 500, 1000, -1000])))
        flags.append("wrong_line")

    v = vendor
    if "bad_gstin" in errors:
        v = dataclasses.replace(vendor, gstin=corrupt_gstin(rng, vendor.gstin))
        flags.append("bad_gstin")

    intra = vendor.gstin[:2] == buyer.gstin[:2]
    half = Decimal(vendor.rate) / 2 / 100
    cgst = sgst = (taxable * half).quantize(Q) if intra else Decimal("0")
    igst = Decimal("0") if intra else (taxable * Decimal(vendor.rate) / 100).quantize(Q)
    true_total = taxable + cgst + sgst + igst
    total = true_total
    if "wrong_total" in errors:
        total = true_total + Decimal(rng.choice([9, 18, 45, 90, 100, 270, 900, 1000])) * rng.choice([1, -1])
        flags.append("wrong_total")

    number = vendor.inv_format.format(fy=_fy(when), n=vendor.counter)
    vendor.counter += rng.randint(1, 3)
    inv = GenInvoice(vendor=v, buyer=buyer, number=number, date=when, items=items, rate=vendor.rate,
                     taxable=taxable, cgst=cgst, sgst=sgst, igst=igst, total=total, flags=flags,
                     po_number=f"PO-{rng.randint(1000, 9999)}", due_date=when + timedelta(days=rng.choice([15, 30, 45])))
    if vendor.template in QR_TEMPLATES and rng.random() < qr_prob:
        # The QR is what was registered with the IRP: it carries the correct total.
        inv.qr = einvoice_qr_payload(rng, seller_gstin=vendor.gstin, buyer_gstin=buyer.gstin, doc_no=number,
                                     doc_date=when.strftime("%d/%m/%Y"), total=true_total, item_count=len(items),
                                     main_hsn=items[0].hsn)
    return inv


def gold(inv: GenInvoice) -> dict:
    s = lambda d: str(d.quantize(Q))  # noqa: E731
    return {
        "vendor_name": inv.vendor.name, "vendor_gstin": inv.vendor.gstin, "buyer_gstin": inv.buyer.gstin,
        "invoice_number": inv.number, "invoice_date": inv.date.isoformat(),
        "line_items": [{"description": it.desc, "hsn_sac": it.hsn, "quantity": str(it.qty), "unit_price": s(it.rate),
                        "amount": s(it.amount)} for it in inv.items],
        "taxable_value": s(inv.taxable),
        "cgst": s(inv.cgst) if inv.intra else None, "sgst": s(inv.sgst) if inv.intra else None,
        "igst": None if inv.intra else s(inv.igst), "grand_total": s(inv.total),
    }


def gold_to_invoice(g: dict) -> Invoice:
    """Gold label dict (as written to labels/*.json) -> Invoice, for evaluation and tests."""
    d = lambda v: Decimal(v) if v is not None else None  # noqa: E731
    return Invoice(vendor_name=g["vendor_name"], vendor_gstin=g["vendor_gstin"], buyer_gstin=g["buyer_gstin"],
                   invoice_number=g["invoice_number"], invoice_date=date.fromisoformat(g["invoice_date"]),
                   taxable_value=d(g["taxable_value"]), cgst=d(g["cgst"]), sgst=d(g["sgst"]), igst=d(g["igst"]),
                   grand_total=d(g["grand_total"]),
                   line_items=[LineItem(description=i["description"], hsn_sac=i["hsn_sac"], quantity=d(i["quantity"]),
                                        unit_price=d(i["unit_price"]), amount=d(i["amount"])) for i in g["line_items"]])


def save_sample(inv: GenInvoice, out_dir: Path, sample_id: str, rng: random.Random, *, photo: bool,
                extra: dict | None = None) -> dict:
    img, words = render(inv)
    if photo:
        img, words = degrade(img, words, rng)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    name = f"{sample_id}.jpg" if photo else f"{sample_id}.png"
    img.save(out_dir / "images" / name, **({"quality": 92} if photo else {}))
    rec = {"id": sample_id, "image": f"images/{name}", "template": inv.vendor.template, "photo": photo,
           "flags": inv.flags, "qr": inv.qr, "invoice": gold(inv), "words": words, **(extra or {})}
    (out_dir / "labels" / f"{sample_id}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def _random_date(rng: random.Random) -> date:
    return date(2026, 4, 1) + timedelta(days=rng.randint(0, 260))


def generate_split(out_dir: Path, n: int, vendors: list[Vendor], buyers: list[Party], rng: random.Random,
                   photo_ratio: float, prefix: str) -> None:
    for i in range(n):
        inv = make_invoice(rng, rng.choice(vendors), rng.choice(buyers), _random_date(rng))
        save_sample(inv, out_dir, f"{prefix}_{i:04d}", rng, photo=rng.random() < photo_ratio)


def generate_audit_stream(out_dir: Path, n: int, vendors: list[Vendor], buyers: list[Party], rng: random.Random) -> None:
    """A chronological stream of invoices with seeded problems, for testing validation, duplicate and
    anomaly detection. Each label file records which problems were seeded and which invoice a duplicate copies."""
    start = date(2026, 4, 1)
    history: list[tuple[str, GenInvoice]] = []
    per_vendor: dict[str, int] = {}
    for i in range(n):
        sid = f"audit_{i:04d}"
        when = start + timedelta(days=int(i * 260 / n))
        r = rng.random()
        if history and r < 0.07:  # duplicate: same invoice scanned again (printed errors come along)
            orig_id, orig = rng.choice(history)
            dup = copy.deepcopy(orig)
            dup.flags = ["duplicate"] + orig.flags
            save_sample(dup, out_dir, sid, rng, photo=True, extra={"duplicate_of": orig_id})
            continue
        clean_history = [(i, h) for i, h in history if not h.flags]
        if clean_history and r < 0.12:  # hard negative: recurring invoice, same items/amount, new number and date
            orig_id, orig = rng.choice(clean_history)
            rec = copy.deepcopy(orig)
            rec.number = orig.vendor.inv_format.format(fy=_fy(when), n=orig.vendor.counter)
            orig.vendor.counter += 1
            rec.date, rec.flags = when, []
            rec.vendor = next(v for v in vendors if v.name == orig.vendor.name)
            save_sample(rec, out_dir, sid, rng, photo=True, extra={"recurring_of": orig_id})
            continue
        vendor = rng.choice(vendors)
        errors: tuple[str, ...] = ()
        e = rng.random()
        if e < 0.07:
            errors = ("wrong_total",)
        elif e < 0.13:
            errors = ("wrong_line",)
        elif e < 0.18:
            errors = ("bad_gstin",)
        elif e < 0.26 and per_vendor.get(vendor.name, 0) >= 5:
            errors = ("price_anomaly",)
        inv = make_invoice(rng, vendor, rng.choice(buyers), when, errors=errors)
        per_vendor[vendor.name] = per_vendor.get(vendor.name, 0) + 1
        save_sample(inv, out_dir, sid, rng, photo=True)
        history.append((sid, inv))


def build_vendors(rng: random.Random, templates: list[str], per_template: int) -> list[Vendor]:
    return [make_vendor(rng, t) for t in templates for _ in range(per_template)]


def build_buyers(rng: random.Random, n: int) -> list[Party]:
    return [make_party(rng) for _ in range(n)]
