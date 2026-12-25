"""Render a synthetic invoice to an image, recording a box and label for every word.

Layouts: T1–T5 are fixed training layouts. TR is a procedurally varied training layout (added for the
v2 model). T6 and T7 are held out and use label wording ("Document No.", "Assessable Value", "Voucher No",
"Bill Amount", ...) the model never sees in training; T7 was written before v2 was trained.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFont

from invoiceguard.synth.catalog import STATES, Party, Vendor
from invoiceguard.synth.formatting import amount_in_words, fmt_amount

W, H, M = 1240, 1754, 80
TRAIN_TEMPLATES = ["T1", "T2", "T3", "T4", "T5"]
HOLDOUT_TEMPLATES = ["T6"]
EXTRA_TRAIN_TEMPLATES = ["TR"]
HOLDOUT2_TEMPLATES = ["T7"]

_FONT_FILES = {
    "arial": ("arial.ttf", "arialbd.ttf"), "calibri": ("calibri.ttf", "calibrib.ttf"),
    "verdana": ("verdana.ttf", "verdanab.ttf"), "tahoma": ("tahoma.ttf", "tahomabd.ttf"),
    "times": ("times.ttf", "timesbd.ttf"), "georgia": ("georgia.ttf", "georgiab.ttf"),
    "segoeui": ("segoeui.ttf", "segoeuib.ttf"),
}
_FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]


@lru_cache(maxsize=256)
def get_font(name: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    regular, bold_file = _FONT_FILES.get(name, _FONT_FILES["arial"])
    for d in _FONT_DIRS:
        p = d / (bold_file if bold else regular)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    for d in _FONT_DIRS:  # fallback for Linux/Docker
        p = d / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


@dataclass
class GenItem:
    desc: str
    hsn: str
    qty: int
    rate: Decimal
    amount: Decimal  # as printed


@dataclass
class GenInvoice:
    vendor: Vendor
    buyer: Party
    number: str
    date: date
    items: list[GenItem]
    rate: int
    taxable: Decimal
    cgst: Decimal
    sgst: Decimal
    igst: Decimal
    total: Decimal
    qr: str | None = None
    flags: list[str] = field(default_factory=list)
    po_number: str = ""
    due_date: date | None = None

    @property
    def date_str(self) -> str:
        return self.date.strftime(self.vendor.date_format)

    @property
    def intra(self) -> bool:
        return self.vendor.gstin[:2] == self.buyer.gstin[:2]

    def amt(self, v: Decimal) -> str:
        return fmt_amount(v, self.vendor.amount_style)


class Canvas:
    def __init__(self, font: str):
        self.img = Image.new("RGB", (W, H), "white")
        self.draw = ImageDraw.Draw(self.img)
        self.font_name = font
        self.words: list[dict] = []
        self.qr_box: tuple[int, int, int, int] | None = None

    def f(self, size: int, bold: bool = False):
        return get_font(self.font_name, size, bold)

    def width(self, s: str, size: int = 22, bold: bool = False) -> float:
        return self.draw.textlength(s, font=self.f(size, bold))

    def text(self, x: float, y: float, s: str, size: int = 22, bold: bool = False, label: str = "O",
             row: int | None = None, align: str = "left", color=(20, 20, 20)) -> float:
        """Draw text, record word boxes, return the x where the text ends."""
        if not s:
            return x
        font = self.f(size, bold)
        w = self.draw.textlength(s, font=font)
        if align == "right":
            x -= w
        elif align == "center":
            x -= w / 2
        self.draw.text((x, y), s, font=font, fill=color)
        _, top, _, bottom = font.getbbox("Ag")
        for m in re.finditer(r"\S+", s):
            x0 = x + self.draw.textlength(s[:m.start()], font=font)
            x1 = x + self.draw.textlength(s[:m.end()], font=font)
            self.words.append({"text": m.group(), "box": [round(x0, 1), round(y + top, 1), round(x1, 1), round(y + bottom, 1)],
                               "label": label, "row": row})
        return x + w

    def kv(self, x: float, y: float, key: str, value: str, label: str, size: int = 22, gap: int = 10,
           bold_value: bool = False, value_x: float | None = None) -> float:
        end = self.text(x, y, key, size)
        return self.text(value_x if value_x is not None else end + gap, y, value, size, bold=bold_value, label=label)

    def hline(self, y: float, x0: float = M, x1: float = W - M, width: int = 2):
        self.draw.line([(x0, y), (x1, y)], fill=(60, 60, 60), width=width)

    def rect(self, x0, y0, x1, y1, width: int = 2):
        self.draw.rectangle([x0, y0, x1, y1], outline=(60, 60, 60), width=width)

    def paste_qr(self, img: Image.Image, x: int, y: int) -> int:
        self.img.paste(img, (int(x), int(y)))
        self.qr_box = (int(x), int(y), int(x) + img.size[0], int(y) + img.size[1])
        return img.size[0]


@lru_cache(maxsize=64)
def qr_image(payload: str, box: int = 4) -> Image.Image:
    """Whole-pixel modules (no resampling) and the standard 4-module quiet zone, so it stays decodable."""
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_L, border=4, box_size=box)
    qr.add_data(payload)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


ITEM_LABELS = {"desc": "ITEM_DESC", "hsn": "ITEM_HSN", "qty": "ITEM_QTY", "rate": "ITEM_RATE", "amount": "ITEM_AMOUNT"}


def _table(cv: Canvas, inv: GenInvoice, y: float, cols: list[tuple[str, str, float, str]], *, x0: float = M,
           x1: float = W - M, size: int = 21, grid: bool = False, row_h: int = 42) -> float:
    """cols: (key, header, relative width, align). Returns y below the table."""
    total_w = sum(c[2] for c in cols)
    xs, cur = [], x0
    for c in cols:
        w = (x1 - x0) * c[2] / total_w
        xs.append((cur, cur + w))
        cur += w
    if grid:
        cv.rect(x0, y - 8, x1, y + row_h * (len(inv.items) + 1) + 4)
    else:
        cv.hline(y - 8, x0, x1)
    for (_key, header, _, align), (a, b) in zip(cols, xs, strict=True):
        cv.text(b - 8 if align == "right" else a + 8, y, header, size, bold=True, align=align)
    y += row_h
    cv.hline(y - 8, x0, x1, width=1)
    for r, it in enumerate(inv.items):
        values = {"sl": str(r + 1), "desc": it.desc, "hsn": it.hsn, "qty": str(it.qty),
                  "rate": inv.amt(it.rate), "amount": inv.amt(it.amount)}
        for (key, _, _, align), (a, b) in zip(cols, xs, strict=True):
            cv.text(b - 8 if align == "right" else a + 8, y, values[key], size,
                    label=ITEM_LABELS.get(key, "O"), row=r if key in ITEM_LABELS else None, align=align)
        y += row_h
    cv.hline(y - 8, x0, x1)
    return y + 10


def _totals(cv: Canvas, inv: GenInvoice, y: float, names: dict[str, str], *, key_x: float, val_x: float,
            size: int = 22, rs: bool = False, show_rate: bool = True) -> float:
    half = Decimal(inv.rate) / 2
    rows = [(names["taxable"], inv.taxable, "TAXABLE", False)]
    if inv.intra:
        rows += [(names["cgst"] + (f" @ {half:g}%" if show_rate else ""), inv.cgst, "CGST", False),
                 (names["sgst"] + (f" @ {half:g}%" if show_rate else ""), inv.sgst, "SGST", False)]
    else:
        rows += [(names["igst"] + (f" @ {inv.rate}%" if show_rate else ""), inv.igst, "IGST", False)]
    rows += [(names["total"], inv.total, "TOTAL", True)]
    for key, value, label, bold in rows:
        cv.text(key_x, y, key, size, bold=bold)
        end_x = val_x
        cv.text(end_x, y, inv.amt(value), size, bold=bold, label=label, align="right")
        if rs:
            cv.text(end_x - cv.width(inv.amt(value), size, bold) - 12, y, "Rs.", size, align="right")
        y += size + 18
    return y


def _footer(cv: Canvas, inv: GenInvoice, y: float, size: int = 19, sign_right: bool = True):
    cv.text(M, y, "Amount in words: " + amount_in_words(inv.total), size)
    y += size + 14
    acct = zlib.crc32(inv.vendor.gstin.encode()) * 7 % 10**11
    cv.text(M, y, f"Bank: State Bank of India  A/c No: {acct:011d}  IFSC: SBIN000{acct % 10000:04d}", size)
    y += size + 14
    cv.text(M, y, "Terms: Goods once sold will not be taken back. Subject to local jurisdiction.", size - 2)
    sx = W - M if sign_right else M + 400
    cv.text(sx - 300 if sign_right else M, y + 60, "For", size)
    cv.text((sx - 300 if sign_right else M) + cv.width("For ", size), y + 60, inv.vendor.name, size, bold=True, label="VENDOR_NAME")
    cv.text(sx - 300 if sign_right else M, y + 130, "Authorised Signatory", size)


def _addr(cv: Canvas, x: float, y: float, lines: list[str], size: int = 20, align: str = "left") -> float:
    for line in lines:
        cv.text(x, y, line, size, align=align)
        y += size + 10
    return y


# --- templates ---------------------------------------------------------------------------------

def t1(cv: Canvas, inv: GenInvoice):
    v, b = inv.vendor, inv.buyer
    cv.text(M, 70, v.name, 34, bold=True, label="VENDOR_NAME")
    y = _addr(cv, M, 125, v.address)
    cv.kv(M, y, "GSTIN:", v.gstin, "VENDOR_GSTIN", 21)
    cv.text(M, y + 34, f"Phone: {v.phone}", 20)
    cv.text(W - M, 70, "TAX INVOICE", 32, bold=True, align="right")
    mx = 760
    cv.kv(mx, 140, "Invoice No:", inv.number, "INVOICE_NO", 22, value_x=mx + 175)
    cv.kv(mx, 180, "Date:", inv.date_str, "INVOICE_DATE", 22, value_x=mx + 175)
    cv.kv(mx, 220, "Place of Supply:", STATES[b.state], "O", 20, value_x=mx + 175)
    cv.kv(mx, 255, "PO Ref:", inv.po_number, "O", 20, value_x=mx + 175)
    cv.hline(330)
    cv.text(M, 350, "Bill To:", 22, bold=True)
    cv.text(M, 385, b.name, 22, bold=True)
    y = _addr(cv, M, 420, b.address)
    cv.kv(M, y, "GSTIN:", b.gstin, "BUYER_GSTIN", 21)
    cv.text(M, y + 34, f"State Code: {b.state}", 20)
    y = _table(cv, inv, 600, [("sl", "Sl", 0.06, "left"), ("desc", "Description", 0.42, "left"), ("hsn", "HSN", 0.12, "left"),
                              ("qty", "Qty", 0.08, "right"), ("rate", "Rate", 0.15, "right"), ("amount", "Amount", 0.17, "right")])
    y = _totals(cv, inv, y + 10, {"taxable": "Taxable Value", "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "total": "Grand Total"},
                key_x=720, val_x=W - M)
    if inv.qr:
        y += cv.paste_qr(qr_image(inv.qr), M, int(y) - 40) - 30
    _footer(cv, inv, y + 30)


def t2(cv: Canvas, inv: GenInvoice):
    v, b = inv.vendor, inv.buyer
    cv.text(W / 2, 60, "TAX INVOICE", 30, bold=True, align="center")
    cv.text(W / 2, 110, v.name, 32, bold=True, label="VENDOR_NAME", align="center")
    y = _addr(cv, W / 2, 160, v.address, align="center")
    gw = cv.width("GSTIN : " + v.gstin, 21)
    cv.kv(W / 2 - gw / 2, y, "GSTIN :", v.gstin, "VENDOR_GSTIN", 21)
    cv.hline(300)
    cv.kv(M, 320, "Invoice # :", inv.number, "INVOICE_NO", 22)
    cv.kv(700, 320, "Invoice Date :", inv.date_str, "INVOICE_DATE", 22)
    cv.hline(365)
    cv.text(M, 385, "Billed To", 22, bold=True)
    cv.text(680, 385, "Shipped To", 22, bold=True)
    cv.text(M, 420, b.name, 21)
    cv.text(680, 420, b.name, 21)
    y = _addr(cv, M, 455, b.address)
    _addr(cv, 680, 455, b.address)
    cv.kv(M, y, "GSTIN :", b.gstin, "BUYER_GSTIN", 21)
    y = _table(cv, inv, 610, [("sl", "S.No", 0.07, "left"), ("desc", "Item", 0.40, "left"), ("hsn", "HSN/SAC", 0.13, "left"),
                              ("qty", "Qty", 0.08, "right"), ("rate", "Unit Price", 0.15, "right"), ("amount", "Total", 0.17, "right")], grid=True)
    y = _totals(cv, inv, y + 15, {"taxable": "Sub Total", "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "total": "Total Amount"},
                key_x=700, val_x=W - M, rs=True)
    if inv.qr:
        q = qr_image(inv.qr)
        y += cv.paste_qr(q, W - M - q.size[0], y + 10) - 10
    _footer(cv, inv, y + 40)


def t3(cv: Canvas, inv: GenInvoice):
    v, b = inv.vendor, inv.buyer
    cx, right = (M + 820) / 2, 820
    cv.text(cx, 60, v.name, 28, bold=True, label="VENDOR_NAME", align="center")
    y = _addr(cv, cx, 105, v.address, 19, align="center")
    gw = cv.width("GSTIN No. " + v.gstin, 20)
    cv.kv(cx - gw / 2, y, "GSTIN No.", v.gstin, "VENDOR_GSTIN", 20)
    cv.text(cx, y + 45, "GST INVOICE", 24, bold=True, align="center")
    y += 95
    cv.kv(M, y, "Bill No.", inv.number, "INVOICE_NO", 21)
    dw = cv.width("Dated " + inv.date_str, 21)
    cv.kv(right - dw, y, "Dated", inv.date_str, "INVOICE_DATE", 21)
    y += 45
    cv.text(M, y, "M/s. " + b.name, 21)
    cv.kv(M, y + 35, "Party GSTIN:", b.gstin, "BUYER_GSTIN", 20)
    y = _table(cv, inv, y + 100, [("desc", "Particulars", 0.44, "left"), ("hsn", "HSN", 0.13, "left"), ("qty", "Qty", 0.09, "right"),
                                  ("rate", "Rate", 0.16, "right"), ("amount", "Amt", 0.18, "right")], x1=right, size=20, row_h=38)
    y = _totals(cv, inv, y + 5, {"taxable": "Taxable Amt", "cgst": "Add: CGST", "sgst": "Add: SGST", "igst": "Add: IGST", "total": "Net Amount"},
                key_x=420, val_x=right, size=21, show_rate=False)
    cv.text(cx, y + 30, "Thank you, visit again!", 20, align="center")
    cv.text(M, y + 80, amount_in_words(inv.total), 18)


def t4(cv: Canvas, inv: GenInvoice):
    v, b = inv.vendor, inv.buyer
    cv.text(M, 70, "Billed To:", 21, bold=True)
    cv.text(M, 105, b.name, 22, bold=True)
    y = _addr(cv, M, 140, b.address)
    cv.kv(M, y, "GSTIN/UIN:", b.gstin, "BUYER_GSTIN", 20)
    cv.text(W - M, 70, v.name, 30, bold=True, label="VENDOR_NAME", align="right")
    y2 = _addr(cv, W - M, 120, v.address, align="right")
    gw = cv.width("GSTIN/UIN: " + v.gstin, 20)
    cv.kv(W - M - gw, y2, "GSTIN/UIN:", v.gstin, "VENDOR_GSTIN", 20)
    cv.text(W - M, y2 + 34, v.email, 19, align="right")
    cv.text(W / 2, 300, "INVOICE", 30, bold=True, align="center")
    cv.kv(M, 360, "Inv. No.:", inv.number, "INVOICE_NO", 21)
    cv.kv(470, 360, "Inv. Date:", inv.date_str, "INVOICE_DATE", 21)
    cv.kv(850, 360, "Due Date:", inv.due_date.strftime(v.date_format) if inv.due_date else "", "O", 21)
    y = _table(cv, inv, 440, [("sl", "#", 0.05, "left"), ("desc", "Description of Goods", 0.41, "left"), ("hsn", "HSN Code", 0.13, "left"),
                              ("qty", "Quantity", 0.11, "right"), ("rate", "Rate (Rs.)", 0.14, "right"), ("amount", "Value", 0.16, "right")], grid=True)
    y = _totals(cv, inv, y + 15, {"taxable": "Total Taxable", "cgst": "CGST Amt", "sgst": "SGST Amt", "igst": "IGST Amt", "total": "Invoice Total"},
                key_x=680, val_x=W - M, show_rate=False)
    if inv.qr:
        q = qr_image(inv.qr)
        y += cv.paste_qr(q, W - M - q.size[0], int(y) + 10) + 10
    _footer(cv, inv, y + 30, sign_right=False)


def t5(cv: Canvas, inv: GenInvoice):
    v, b = inv.vendor, inv.buyer
    cv.text(M, 70, v.name, 30, bold=True, label="VENDOR_NAME")
    y = _addr(cv, M, 118, v.address)
    cv.kv(M, y, "Supplier GSTIN:", v.gstin, "VENDOR_GSTIN", 20)
    cv.text(M, y + 32, v.email, 19)
    bx = 820
    cv.rect(bx - 20, 60, W - M, 270)
    cv.text(bx, 75, "Invoice Number", 19, bold=True)
    cv.text(bx, 105, inv.number, 22, label="INVOICE_NO")
    cv.text(bx, 150, "Invoice Date", 19, bold=True)
    cv.text(bx, 180, inv.date_str, 22, label="INVOICE_DATE")
    cv.text(bx, 225, f"Order: {inv.po_number}", 19)
    cv.text(M, 330, "Recipient:", 21, bold=True)
    cv.text(M, 365, b.name, 21)
    y = _addr(cv, M, 400, b.address)
    cv.kv(M, y, "Recipient GSTIN:", b.gstin, "BUYER_GSTIN", 20)
    y = _table(cv, inv, 580, [("sl", "#", 0.05, "left"), ("desc", "Product", 0.43, "left"), ("hsn", "HSN", 0.12, "left"),
                              ("qty", "Qty", 0.08, "right"), ("rate", "Price", 0.15, "right"), ("amount", "Line Total", 0.17, "right")])
    y = _totals(cv, inv, y + 10, {"taxable": "Taxable Value", "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "total": "Payable"},
                key_x=720, val_x=W - M, rs=True)
    if inv.qr:
        y += cv.paste_qr(qr_image(inv.qr), M, int(y) - 60) - 50
    _footer(cv, inv, y + 30)


def t6(cv: Canvas, inv: GenInvoice):
    """Held-out layout: new label wording, HSN-first table, vendor GSTIN only in the footer."""
    v, b = inv.vendor, inv.buyer
    cv.text(M, 60, v.name, 30, bold=True, label="VENDOR_NAME")
    y = _addr(cv, M, 108, v.address)
    cv.text(M, y, f"Tel {v.phone}", 19)
    cv.text(W - M, 60, "TAX INVOICE - ORIGINAL FOR RECIPIENT", 22, bold=True, align="right")
    cv.hline(300)
    cv.kv(M, 320, "Document No.", inv.number, "INVOICE_NO", 21, value_x=M + 190)
    cv.kv(M, 355, "Doc Date", inv.date_str, "INVOICE_DATE", 21, value_x=M + 190)
    cv.kv(M, 390, "Reverse Charge", "No", "O", 21, value_x=M + 190)
    cv.text(650, 320, "Customer", 21, bold=True)
    cv.text(650, 355, b.name, 21)
    y = _addr(cv, 650, 390, b.address, 19)
    cv.kv(650, y, "Customer GSTIN", b.gstin, "BUYER_GSTIN", 20)
    y = _table(cv, inv, 560, [("hsn", "HSN Code", 0.13, "left"), ("desc", "Goods Description", 0.44, "left"), ("qty", "Units", 0.09, "right"),
                              ("rate", "Unit Cost", 0.16, "right"), ("amount", "Net Value", 0.18, "right")], grid=True)
    y = _totals(cv, inv, y + 15, {"taxable": "Assessable Value", "cgst": "Central Tax", "sgst": "State Tax", "igst": "Integrated Tax",
                                  "total": "Amount Payable"}, key_x=680, val_x=W - M)
    cv.text(M, y + 30, "Amount in words: " + amount_in_words(inv.total), 19)
    cv.kv(M, y + 75, "Our GSTIN", v.gstin, "VENDOR_GSTIN", 20)
    cv.text(M, y + 110, "Declaration: We declare that this invoice shows the actual price of the goods described.", 17)
    if inv.qr:
        q = qr_image(inv.qr)
        cv.paste_qr(q, W - M - q.size[0], y + 150)
        cv.text(M, y + 220, "Authorised Signatory", 19)
    else:
        cv.text(W - M, y + 180, "Authorised Signatory", 19, align="right")


def t7(cv: Canvas, inv: GenInvoice):
    """Second held-out layout, written before the v2 model was trained and never trained on.
    Buyer block first, supplier block on the right, meta in a boxed row, own wording throughout."""
    v, b = inv.vendor, inv.buyer
    cv.rect(M, 50, W - M, 110)
    cv.text(W / 2, 62, "GST SALES VOUCHER", 28, bold=True, align="center")
    cv.text(M, 140, "Consignee", 20, bold=True)
    cv.text(M, 172, b.name, 22, bold=True)
    y = _addr(cv, M, 206, b.address, 19)
    cv.kv(M, y, "Consignee GST Regn. No.", b.gstin, "BUYER_GSTIN", 19)
    rx = 700
    cv.text(rx, 140, "Supplier", 20, bold=True)
    cv.text(rx, 172, v.name, 22, bold=True, label="VENDOR_NAME")
    y2 = _addr(cv, rx, 206, v.address, 19)
    cv.kv(rx, y2, "GST Regn. No.", v.gstin, "VENDOR_GSTIN", 19)
    cv.rect(M, 360, W - M, 440)
    cw = (W - 2 * M) / 3
    cv.text(M + 14, 372, "Voucher No", 18, bold=True)
    cv.text(M + 14, 402, inv.number, 21, label="INVOICE_NO")
    cv.text(M + cw + 14, 372, "Voucher Date", 18, bold=True)
    cv.text(M + cw + 14, 402, inv.date_str, 21, label="INVOICE_DATE")
    cv.text(M + 2 * cw + 14, 372, "Mode of Payment", 18, bold=True)
    cv.text(M + 2 * cw + 14, 402, "NEFT", 21)
    y = _table(cv, inv, 500, [("sl", "Sr", 0.06, "left"), ("desc", "Item Details", 0.40, "left"), ("qty", "Nos", 0.08, "right"),
                              ("rate", "Price/Unit", 0.15, "right"), ("hsn", "Tariff", 0.13, "left"), ("amount", "Gross", 0.18, "right")],
               grid=True, size=20, row_h=40)
    y = _totals(cv, inv, y + 15, {"taxable": "Value of Supply", "cgst": "C.GST", "sgst": "S.GST", "igst": "I.GST",
                                  "total": "Bill Amount"}, key_x=700, val_x=W - M)
    if inv.qr:
        q = qr_image(inv.qr)
        cv.paste_qr(q, M, y + 10)
        y += q.size[1] + 20
    _footer(cv, inv, y + 30)


# --- TR: procedurally varied layout, used for TRAINING only ----------------------------------------
# Word lists deliberately exclude every key/heading used by the held-out layouts T6 and T7, so the
# unseen-layout tests still measure generalisation to wording the model never saw.
_HELDOUT_WORDS = {"Document No.", "Doc Date", "Customer", "Customer GSTIN", "Our GSTIN", "Assessable Value", "Central Tax",
                  "State Tax", "Integrated Tax", "Amount Payable", "Goods Description", "Units", "Unit Cost", "Net Value",
                  "HSN Code", "Consignee", "Consignee GST Regn. No.", "GST Regn. No.", "Supplier", "Voucher No", "Voucher Date",
                  "Item Details", "Nos", "Price/Unit", "Tariff", "Gross", "Value of Supply", "C.GST", "S.GST", "I.GST", "Bill Amount"}
TR_WORDS = {
    "title": ["TAX INVOICE", "INVOICE", "GST INVOICE", "BILL OF SUPPLY", "RETAIL INVOICE", "Tax Invoice", "SALES INVOICE"],
    "inv": ["Invoice No:", "Invoice # :", "Bill No.", "Inv. No.:", "Invoice Number", "Invoice Ref:", "Tax Invoice No.",
            "Inv #", "Invoice ID:", "Bill Number:", "Serial No.:", "Invoice No."],
    "date": ["Date:", "Invoice Date :", "Dated", "Inv. Date:", "Invoice Date", "Date of Invoice:", "Bill Date:", "Dt.",
             "Date of Issue:", "Issued On:"],
    "vgstin": ["GSTIN:", "GSTIN :", "GSTIN No.", "GSTIN/UIN:", "Supplier GSTIN:", "GST No:", "Seller GSTIN:", "Vendor GSTIN:",
               "GSTIN Number:", "GSTIN No:"],
    "bgstin": ["GSTIN:", "Party GSTIN:", "GSTIN/UIN:", "Recipient GSTIN:", "Buyer GSTIN:", "Client GSTIN:", "Bill-to GSTIN:",
               "GST No:", "Purchaser GSTIN:"],
    "buyer": ["Bill To:", "Billed To", "Recipient:", "Buyer:", "Sold To:", "Client:", "Details of Receiver", "Party:",
              "Invoice To:", "Purchaser:"],
    "taxable": ["Taxable Value", "Sub Total", "Taxable Amt", "Total Taxable", "Subtotal", "Taxable Amount", "Total Before Tax"],
    "cgst": ["CGST", "Add: CGST", "CGST Amt", "CGST Amount", "Output CGST"],
    "sgst": ["SGST", "Add: SGST", "SGST Amt", "SGST Amount", "Output SGST"],
    "igst": ["IGST", "Add: IGST", "IGST Amt", "IGST Amount", "Output IGST"],
    "total": ["Grand Total", "Total Amount", "Net Amount", "Invoice Total", "Payable", "Total Due", "Balance Due", "Total (INR)",
              "Amount Due", "Total Invoice Value"],
    "desc": ["Description", "Item", "Particulars", "Description of Goods", "Product", "Item Name", "Goods", "Service Description"],
    "hsn": ["HSN", "HSN/SAC", "HSN No.", "HSN / SAC"],
    "qty": ["Qty", "Quantity", "Qty.", "No. of Units"],
    "rate": ["Rate", "Unit Price", "Price", "Rate (Rs.)", "Rate/Unit", "Unit Rate"],
    "amount": ["Amount", "Total", "Amt", "Value", "Line Total"],
    "sl": ["Sl", "S.No", "#", "Sr. No."],
    "noise": ["PO Ref:", "Place of Supply:", "Due Date:", "Order:", "Vehicle No:", "E-Way Bill:", "Challan No:", "Terms:"],
}
assert not any(w in _HELDOUT_WORDS for ws in TR_WORDS.values() for w in ws), "TR wording overlaps a held-out layout"


def tr(cv: Canvas, inv: GenInvoice):
    """Random arrangement per invoice (seeded by its number): block positions, wording, sizes, column order."""
    import random as _random

    v, b = inv.vendor, inv.buyer
    r = _random.Random(zlib.crc32(f"{inv.number}|{v.gstin}|{inv.date}".encode()))
    pick = lambda k: r.choice(TR_WORDS[k])  # noqa: E731
    big, mid, small = r.randint(26, 36), r.randint(19, 23), r.randint(17, 20)

    def kv(x, y, key, value, label, size, stacked):
        if stacked:
            cv.text(x, y, key, size - 1, bold=True)
            cv.text(x, y + size + 6, value, size + 1, label=label)
            return y + 2 * size + 14
        aligned = r.random() < 0.4  # values in a column instead of right after the key
        cv.kv(x, y, key, value, label, size, value_x=x + 190 if aligned and cv.width(key, size) < 175 else None)
        return y + size + 14

    def vendor_block(x, y, align):
        cv.text(x, y, v.name, big, bold=True, label="VENDOR_NAME", align=align)
        y = _addr(cv, x, y + big + 14, v.address, small, align=align)
        key = pick("vgstin")
        line_w = cv.width(key + " " + v.gstin, small + 1)
        gx = x - line_w if align == "right" else x - line_w / 2 if align == "center" else x
        cv.kv(gx, y, key, v.gstin, "VENDOR_GSTIN", small + 1)
        y += small + 12
        if r.random() < 0.5:
            cv.text(x, y, r.choice([f"Ph: {v.phone}", v.email, f"Tel {v.phone}"]), small - 1, align=align)
            y += small + 10
        return y

    def meta_block(x, y):
        stacked = r.random() < 0.35
        rows = [(pick("inv"), inv.number, "INVOICE_NO"), (pick("date"), inv.date_str, "INVOICE_DATE")]
        for k in r.sample(TR_WORDS["noise"], r.randint(0, 2)):
            rows.append((k, inv.po_number if "PO" in k or "Order" in k else
                         (inv.due_date.strftime(v.date_format) if "Due" in k and inv.due_date else STATES[b.state]
                          if "Place" in k else f"{r.randint(1000, 99999)}"), "O"))
        if r.random() < 0.3:
            rows[0], rows[1] = rows[1], rows[0]
        for key, value, label in rows:
            y = kv(x, y, key, value, label, mid, stacked)
        return y

    def buyer_block(x, y):
        cv.text(x, y, pick("buyer"), mid, bold=True)
        y += mid + 12
        cv.text(x, y, b.name, mid, bold=r.random() < 0.5)
        y = _addr(cv, x, y + mid + 10, b.address, small)
        cv.kv(x, y, pick("bgstin"), b.gstin, "BUYER_GSTIN", small + 1)
        y += small + 12
        if r.random() < 0.4:
            cv.text(x, y, f"State Code: {b.state}", small)
            y += small + 10
        return y

    # header: vendor block left / centre / right, title somewhere, meta beside or below
    title = pick("title")
    style = r.choice(["vl_mr", "vc_below", "vr_ml", "vl_below"])
    y_top = r.randint(50, 80)
    if style == "vc_below":
        cv.text(W / 2, y_top, title, mid + 6, bold=True, align="center")
        y = vendor_block(W / 2, y_top + 50, "center")
        cv.hline(y + 10)
        y = meta_block(M, y + 30)
    elif style == "vr_ml":
        y = vendor_block(W - M, y_top, "right")
        cv.text(M, y_top, title, mid + 8, bold=True)
        meta_block(M, y_top + 60)
        y = max(y, y_top + 200)
    elif style == "vl_below":
        y = vendor_block(M, y_top, "left")
        cv.text(W - M, y_top, title, mid + 8, bold=True, align="right")
        cv.hline(y + 10)
        y = meta_block(r.choice([M, 640]), y + 30)
    else:
        y = vendor_block(M, y_top, "left")
        cv.text(W - M, y_top, title, mid + 8, bold=True, align="right")
        meta_block(r.choice([700, 760, 800]), y_top + 70)
        y = max(y, y_top + 220)
    y += r.randint(15, 40)
    if r.random() < 0.6:
        cv.hline(y)
        y += 20
    by = buyer_block(r.choice([M, M, 620]), y)
    y = by + r.randint(30, 70)

    middle = ["hsn", "qty", "rate"]
    r.shuffle(middle)
    keys = (["sl"] if r.random() < 0.7 else []) + ["desc"] + middle + ["amount"]
    widths = {"sl": 0.08, "desc": 0.36, "hsn": 0.12, "qty": 0.12, "rate": 0.15, "amount": 0.17}
    cols = [(k, pick(k), widths[k], "right" if k in ("qty", "rate", "amount") else "left") for k in keys]
    y = _table(cv, inv, y, cols, size=r.randint(19, 22), grid=r.random() < 0.5, row_h=r.randint(38, 44))
    names = {k: pick(k) for k in ("taxable", "cgst", "sgst", "igst", "total")}
    y = _totals(cv, inv, y + 12, names, key_x=r.choice([620, 680, 720]), val_x=W - M, size=r.randint(20, 23),
                rs=r.random() < 0.3, show_rate=r.random() < 0.6)
    if inv.qr:
        q = qr_image(inv.qr)
        qx = r.choice([M, W - M - q.size[0]])
        cv.paste_qr(q, qx, y + 10)
        y += q.size[1] + 20
    _footer(cv, inv, y + 30, sign_right=r.random() < 0.6)


TEMPLATES = {"T1": t1, "T2": t2, "T3": t3, "T4": t4, "T5": t5, "T6": t6, "T7": t7, "TR": tr}


def render(inv: GenInvoice) -> tuple[Image.Image, list[dict]]:
    cv = Canvas(inv.vendor.font)
    TEMPLATES[inv.vendor.template](cv, inv)
    return cv.img, cv.words
