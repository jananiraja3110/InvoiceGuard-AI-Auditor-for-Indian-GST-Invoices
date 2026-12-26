import math
from decimal import Decimal as D

from invoiceguard.extraction.align import align_labels
from invoiceguard.extraction.assemble import LabeledWord, assemble
from invoiceguard.ocr import Word, refine_words
from invoiceguard.validation.gstin import gstin_checksum

GSTIN = "27ABCDE1234F1Z" + gstin_checksum("27ABCDE1234F1Z")


def lw(text, x, y, label, prob=0.99, w=None):
    w = w or 12 * len(text)
    return LabeledWord(text, (x, y, x + w, y + 20), label, prob)


def sample_words():
    return [
        lw("Shree", 80, 70, "VENDOR_NAME"), lw("Traders", 150, 70, "VENDOR_NAME"),
        lw("GSTIN:", 80, 120, "O"), lw(GSTIN, 160, 120, "VENDOR_GSTIN"),
        lw("Invoice", 700, 120, "O"), lw("No:", 790, 120, "O"), lw("INV/26-27/0042", 840, 120, "INVOICE_NO"),
        lw("10", 840, 160, "INVOICE_DATE"), lw("Jul", 870, 160, "INVOICE_DATE"), lw("2026", 910, 160, "INVOICE_DATE"),
        # two table rows
        lw("Rice", 120, 400, "ITEM_DESC"), lw("25kg", 180, 400, "ITEM_DESC"), lw("1006", 500, 400, "ITEM_HSN"),
        lw("2", 650, 400, "ITEM_QTY"), lw("1,000.00", 750, 400, "ITEM_RATE"), lw("2,000.00", 950, 400, "ITEM_AMOUNT"),
        lw("Sugar", 120, 440, "ITEM_DESC"), lw("1701", 500, 440, "ITEM_HSN"), lw("1", 650, 440, "ITEM_QTY"),
        lw("500.00", 750, 440, "ITEM_RATE"), lw("500.00", 950, 440, "ITEM_AMOUNT"),
        lw("2,500.00", 950, 520, "TAXABLE"), lw("62.50", 950, 560, "CGST"), lw("62.50", 950, 600, "SGST"),
        lw("2,625.00", 950, 640, "TOTAL", prob=0.6),
    ]


def test_assemble_builds_invoice_with_confidence():
    inv = assemble(sample_words())
    assert inv.vendor_name == "Shree Traders"
    assert inv.vendor_gstin == GSTIN
    assert inv.invoice_number == "INV/26-27/0042"
    assert inv.invoice_date.isoformat() == "2026-07-10"
    assert inv.taxable_value == D("2500.00") and inv.cgst == D("62.50") and inv.grand_total == D("2625.00")
    assert inv.igst is None
    assert [it.description for it in inv.line_items] == ["Rice 25kg", "Sugar"]
    assert inv.line_items[0].amount == D("2000.00") and inv.line_items[1].quantity == D("1")
    assert inv.confidence["grand_total"] == 0.6


def test_two_numbers_in_one_cell_are_never_joined():
    """The model called both the price and the amount a price: 124.17 and 1,241.70, not 124171241.70."""
    row = [lw("Soap", 120, 400, "ITEM_DESC"), lw("10", 650, 400, "ITEM_QTY"), lw("Nos", 680, 400, "ITEM_QTY"),
           lw("124.17", 750, 400, "ITEM_RATE"), lw("1,241.70", 950, 400, "ITEM_RATE")]
    item = assemble(row).line_items[0]
    assert (item.quantity, item.unit_price, item.amount) == (D("10"), D("124.17"), D("1241.70"))
    whole = [lw("Soap", 120, 400, "ITEM_DESC"), lw("150", 750, 400, "ITEM_RATE"), lw("300", 950, 400, "ITEM_RATE")]
    assert (assemble(whole).line_items[0].unit_price, assemble(whole).line_items[0].amount) == (D("150"), D("300"))
    space = [lw("Soap", 120, 400, "ITEM_DESC"), lw("1", 750, 400, "ITEM_RATE"), lw("234.50", 770, 400, "ITEM_RATE"),
             lw("2,469.00", 950, 400, "ITEM_AMOUNT")]  # OCR read the comma of 1,234.50 as a space
    assert (assemble(space).line_items[0].unit_price, assemble(space).line_items[0].amount) == (D("1234.50"), D("2469.00"))


def test_rows_survive_page_rotation():
    """Rotate every word around the page centre by 3 degrees; rows must still group correctly."""
    a = math.radians(3)
    cx, cy = 620, 877
    rotated = []
    for w in sample_words():
        x0, y0, x1, y1 = w.box
        mx, my = (x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy
        nx, ny = cx + mx * math.cos(a) - my * math.sin(a), cy + mx * math.sin(a) + my * math.cos(a)
        hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
        rotated.append(LabeledWord(w.text, (nx - hw, ny - hh, nx + hw, ny + hh), w.label, w.prob))
    inv = assemble(rotated, skew=a)
    assert len(inv.line_items) == 2
    assert inv.line_items[1].description == "Sugar"


def test_align_sums_overlap_for_merged_tokens():
    gold = [{"box": [100, 10, 120, 30], "label": "INVOICE_DATE"}, {"box": [125, 10, 160, 30], "label": "INVOICE_DATE"},
            {"box": [165, 10, 210, 30], "label": "INVOICE_DATE"}, {"box": [10, 10, 90, 30], "label": "O"}]
    # one OCR token covering all three date words, one covering the key
    assert align_labels([[100, 10, 210, 30], [10, 10, 90, 30]], gold) == ["INVOICE_DATE", "O"]
    assert align_labels([[500, 500, 600, 520]], gold) == ["O"]


def test_refine_words_splits_merged_ocr_tokens():
    words = refine_words([Word("GSTIN:27ABC", (0, 0, 110, 20)), Word("FoodsPvtLtd", (0, 0, 110, 20)),
                          Word("1,234.50", (0, 0, 80, 20))])
    assert [w.text for w in words] == ["GSTIN:", "27ABC", "Foods", "Pvt", "Ltd", "1,234.50"]
    assert words[0].box[2] <= words[1].box[0] + 1e-6
