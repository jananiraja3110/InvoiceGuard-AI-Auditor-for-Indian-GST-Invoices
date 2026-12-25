"""SQLite storage for processed invoices, review status and export."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime, UTC
from pathlib import Path

from invoiceguard.detection.anomaly import PriceHistory, vendor_key
from invoiceguard.detection.duplicates import InvoiceRef
from invoiceguard.schemas import Invoice

SCHEMA = """
CREATE TABLE IF NOT EXISTS invoices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',      -- pending | approved | rejected
    vendor_gstin TEXT, vendor_name TEXT, invoice_number TEXT, invoice_date TEXT, grand_total TEXT,
    invoice_json TEXT NOT NULL,
    result_json TEXT NOT NULL,                    -- issues, duplicates, anomalies, review fields, QR
    ocr_text TEXT NOT NULL DEFAULT ''
);
"""

EXPORT_COLUMNS = ["invoice_id", "vendor_name", "vendor_gstin", "buyer_gstin", "invoice_number", "invoice_date",
                  "line_no", "description", "hsn_sac", "quantity", "unit_price", "amount", "taxable_value", "cgst",
                  "sgst", "igst", "grand_total"]


class Store:
    def __init__(self, path: str | Path = "invoiceguard.db"):
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, file_name: str, inv: Invoice, result: dict, ocr_text: str) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO invoices (file_name, created_at, vendor_gstin, vendor_name, invoice_number, invoice_date,"
                " grand_total, invoice_json, result_json, ocr_text) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (file_name, datetime.now(UTC).isoformat(timespec="seconds"), inv.vendor_gstin, inv.vendor_name,
                 inv.invoice_number, inv.invoice_date.isoformat() if inv.invoice_date else None,
                 str(inv.grand_total) if inv.grand_total is not None else None, inv.model_dump_json(),
                 json.dumps(result, default=str), ocr_text))
            return int(cur.lastrowid)

    def update(self, invoice_id: int, inv: Invoice, result: dict | None = None, status: str | None = None) -> None:
        sets = ["vendor_gstin=?", "vendor_name=?", "invoice_number=?", "invoice_date=?", "grand_total=?", "invoice_json=?"]
        vals: list = [inv.vendor_gstin, inv.vendor_name, inv.invoice_number,
                      inv.invoice_date.isoformat() if inv.invoice_date else None,
                      str(inv.grand_total) if inv.grand_total is not None else None, inv.model_dump_json()]
        if result is not None:
            sets.append("result_json=?")
            vals.append(json.dumps(result, default=str))
        if status is not None:
            sets.append("status=?")
            vals.append(status)
        with self._conn() as c:
            c.execute(f"UPDATE invoices SET {', '.join(sets)} WHERE id=?", (*vals, invoice_id))

    def set_status(self, invoice_id: int, status: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE invoices SET status=? WHERE id=?", (status, invoice_id))

    def get(self, invoice_id: int) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM invoices WHERE id=?", (invoice_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, status: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM invoices", ()
        if status:
            q, args = q + " WHERE status=?", (status,)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY id DESC", args).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["invoice"] = Invoice.model_validate_json(d.pop("invoice_json"))
        d["result"] = json.loads(d.pop("result_json"))
        return d

    def refs(self, exclude_rejected: bool = True) -> list[InvoiceRef]:
        """Earlier invoices, for duplicate detection."""
        out = []
        for r in self.list():
            if exclude_rejected and r["status"] == "rejected":
                continue
            inv: Invoice = r["invoice"]
            out.append(InvoiceRef(str(r["id"]), inv.vendor_gstin, inv.vendor_name, inv.invoice_number, inv.invoice_date,
                                  inv.grand_total, r["ocr_text"]))
        return out

    def price_history(self) -> PriceHistory:
        """Unit prices from approved invoices only, so a rejected anomaly never becomes 'normal'."""
        hist = PriceHistory()
        for r in reversed(self.list("approved")):
            inv: Invoice = r["invoice"]
            hist.add(vendor_key(inv.vendor_gstin, inv.vendor_name), inv.line_items)
        return hist

    def export_rows(self) -> list[dict]:
        rows = []
        for r in reversed(self.list("approved")):
            inv: Invoice = r["invoice"]
            head = {"invoice_id": r["id"], "vendor_name": inv.vendor_name, "vendor_gstin": inv.vendor_gstin,
                    "buyer_gstin": inv.buyer_gstin, "invoice_number": inv.invoice_number,
                    "invoice_date": inv.invoice_date.isoformat() if inv.invoice_date else None,
                    "taxable_value": inv.taxable_value, "cgst": inv.cgst, "sgst": inv.sgst, "igst": inv.igst,
                    "grand_total": inv.grand_total}
            for i, it in enumerate(inv.line_items or [None], start=1):
                rows.append({**head, "line_no": i if it else None,
                             "description": it.description if it else None, "hsn_sac": it.hsn_sac if it else None,
                             "quantity": it.quantity if it else None, "unit_price": it.unit_price if it else None,
                             "amount": it.amount if it else None})
        return rows

    def export_csv(self) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=EXPORT_COLUMNS)
        w.writeheader()
        for row in self.export_rows():
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in EXPORT_COLUMNS})
        return buf.getvalue()

    def export_excel(self) -> bytes:
        import pandas as pd

        buf = io.BytesIO()
        pd.DataFrame(self.export_rows(), columns=EXPORT_COLUMNS).to_excel(buf, index=False, sheet_name="approved_invoices")
        return buf.getvalue()
