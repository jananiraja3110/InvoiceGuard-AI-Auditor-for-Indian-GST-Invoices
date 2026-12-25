from datetime import date
from decimal import Decimal

from PIL import Image

from invoiceguard import pipeline as pl
from invoiceguard.multipage import merge_pages
from invoiceguard.ocr import Page
from invoiceguard.schemas import Invoice, LineItem

GSTIN = "27AAPFU0939F1ZV"


def _item(n: int) -> LineItem:
    return LineItem(description=f"Item {n}", hsn_sac="8471", quantity=Decimal(1), unit_price=Decimal(100), amount=Decimal(100))


def page1() -> Invoice:
    return Invoice(vendor_name="Acme Traders", vendor_gstin=GSTIN, buyer_gstin="29AABCU9603R1ZM", invoice_number="INV-7",
                   invoice_date=date(2026, 5, 1), line_items=[_item(1), _item(2)],
                   confidence={"vendor_gstin": 0.99, "invoice_number": 0.98})


def page2() -> Invoice:
    return Invoice(line_items=[_item(3)], taxable_value=Decimal(300), igst=Decimal(54), grand_total=Decimal(354),
                   confidence={"grand_total": 0.97, "taxable_value": 0.96})


def test_single_page_unchanged():
    inv = page1()
    merged, issues = merge_pages([inv])
    assert merged is inv and issues == []


def test_header_from_first_items_from_all_totals_from_last():
    merged, issues = merge_pages([page1(), page2()])
    assert merged.invoice_number == "INV-7" and merged.vendor_gstin == GSTIN
    assert [i.description for i in merged.line_items] == ["Item 1", "Item 2", "Item 3"]
    assert merged.grand_total == Decimal(354) and merged.igst == Decimal(54) and merged.cgst is None
    assert merged.confidence == {"vendor_gstin": 0.99, "invoice_number": 0.98, "grand_total": 0.97, "taxable_value": 0.96}
    assert issues == []


def test_amounts_come_together_from_last_page_with_a_total():
    p1 = page1().model_copy(update={"taxable_value": Decimal(200), "grand_total": Decimal(236)})  # page subtotal
    merged, _ = merge_pages([p1, page2()])
    assert (merged.taxable_value, merged.grand_total) == (Decimal(300), Decimal(354))


def test_pages_with_different_invoice_numbers_are_reported():
    other = page2().model_copy(update={"invoice_number": "INV-8"})
    merged, issues = merge_pages([page1(), other])
    assert merged.invoice_number == "INV-7"
    assert [i.code for i in issues] == ["PAGES_DISAGREE"] and issues[0].field == "invoice_number"


def test_pipeline_reads_every_page(tmp_path, monkeypatch):
    pages = [Page(Image.new("RGB", (50, 50), "white"), [], "ocr"), Page(Image.new("RGB", (50, 50), "white"), [], "ocr")]
    monkeypatch.setattr(pl, "load_document", lambda path, max_pages=None: pages[:max_pages])
    p = pl.AuditPipeline(db_path=tmp_path / "t.db", use_model=False)
    per_page = iter([page1(), page2()])
    monkeypatch.setattr(p, "extract", lambda page: next(per_page))
    pdf = tmp_path / "two_pages.pdf"
    pdf.write_bytes(b"%PDF-1.4 placeholder")  # load_document is faked above; the file is only kept as the original
    res = p.process_file(pdf)
    assert res.page_count == 2
    assert p.store.get_document(res.invoice_id) == ("two_pages.pdf", b"%PDF-1.4 placeholder")
    assert len(res.invoice.line_items) == 3 and res.invoice.grand_total == Decimal(354)
    assert "MULTI_PAGE" not in {i.code for i in res.issues}
    assert "TOTAL_MISMATCH" not in {i.code for i in res.issues}  # 300 + 54 = 354 across pages
