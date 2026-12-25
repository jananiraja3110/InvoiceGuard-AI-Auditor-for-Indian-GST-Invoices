import random
from datetime import date
from decimal import Decimal as D

from invoiceguard.schemas import Invoice, LineItem
from invoiceguard.storage import Store
from invoiceguard.synth.formatting import einvoice_qr_payload
from invoiceguard.synth.render import qr_image
from invoiceguard.validation.qr import cross_check, decode_qr, parse_einvoice_payload

S, B = "27ABCDE1234F1Z5", "29PQRSX9876K2Z1"


def payload():
    return einvoice_qr_payload(random.Random(0), seller_gstin=S, buyer_gstin=B, doc_no="INV/26-27/0042",
                               doc_date="10/07/2026", total=D("2625.00"), item_count=2, main_hsn="1006")


def test_qr_round_trip_and_payload_parsing():
    from PIL import Image

    page = Image.new("RGB", (900, 900), "white")
    page.paste(qr_image(payload()), (100, 100))
    data = parse_einvoice_payload(decode_qr(page))
    assert data["SellerGstin"] == S and data["DocNo"] == "INV/26-27/0042" and data["TotInvVal"] == 2625.0


def test_cross_check_catches_changed_total_only():
    data = parse_einvoice_payload(payload())
    inv = Invoice(vendor_gstin=S, buyer_gstin=B, invoice_number="INV/26-27/0042", invoice_date=date(2026, 7, 10),
                  grand_total=D("2625.00"))
    assert cross_check(inv, data) == []
    inv.grand_total = D("2725.00")
    issues = cross_check(inv, data)
    assert [i.field for i in issues] == ["grand_total"]


def test_parse_rejects_non_jwt():
    assert parse_einvoice_payload("https://example.com") is None


def test_store_approve_and_export(tmp_path):
    store = Store(tmp_path / "t.db")
    inv = Invoice(vendor_name="Shree Traders", vendor_gstin=S, invoice_number="INV/1", invoice_date=date(2026, 7, 10),
                  taxable_value=D("100"), cgst=D("9"), sgst=D("9"), grand_total=D("118"),
                  line_items=[LineItem(description="Tea", quantity=D("1"), unit_price=D("100"), amount=D("100"))])
    i = store.add("a.png", inv, {"issues": []}, "text")
    assert store.export_csv().count("\n") == 1  # header only: nothing approved yet
    store.set_status(i, "approved")
    csv_text = store.export_csv()
    assert "Shree Traders" in csv_text and "INV/1" in csv_text
    assert store.get(i)["invoice"].grand_total == D("118")
    assert len(store.price_history().prices) == 1
    assert store.export_excel()[:2] == b"PK"  # xlsx is a zip file
