"""SQLite storage for processed invoices, review status, payments, activity log, original documents, settings and export."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import date, datetime, timedelta, UTC
from pathlib import Path

from invoiceguard.detection.anomaly import PriceHistory, vendor_key
from invoiceguard.detection.duplicates import InvoiceRef
from invoiceguard.schemas import HEADER_FIELD_NAMES, Invoice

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
CREATE TABLE IF NOT EXISTS documents (
    invoice_id INTEGER PRIMARY KEY REFERENCES invoices(id) ON DELETE CASCADE,
    file_name TEXT NOT NULL,
    data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (                -- what happened to an invoice after it was added, and when
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    at TEXT NOT NULL,                             -- UTC
    kind TEXT NOT NULL,                           -- checked | corrected | approved | rejected | reopened | paid | unpaid | due_date | note
    detail TEXT NOT NULL DEFAULT '{}'             -- JSON
);
"""

# Columns added after the first release. Old databases get them through _migrate().
NEW_COLUMNS = {
    "due_date": "TEXT",                                   # set from the payment terms; editable, not read from the invoice
    "payment_status": "TEXT NOT NULL DEFAULT 'unpaid'",   # unpaid | paid
    "paid_on": "TEXT",
    "payment_mode": "TEXT",
    "payment_ref": "TEXT",
}
DEFAULT_SETTINGS = {"payment_terms_days": "30", "company_name": "", "company_gstin": ""}
PAYMENT_MODES = ["NEFT", "RTGS", "IMPS", "UPI", "Cheque", "Cash", "Other"]

EXPORT_COLUMNS = ["invoice_id", "vendor_name", "vendor_gstin", "buyer_gstin", "invoice_number", "invoice_date",
                  "line_no", "description", "hsn_sac", "quantity", "unit_price", "amount", "taxable_value", "cgst",
                  "sgst", "igst", "grand_total"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _found(result: dict) -> dict[str, int]:
    """How many problems a check found; goes into the activity log."""
    sev = [i.get("severity") for i in result.get("issues") or []]
    return {"errors": sev.count("error"), "warnings": sev.count("warning")}


def changes(old: Invoice, new: Invoice) -> dict[str, list[str | None]]:
    """Main fields that differ, as {field: [before, after]}. Equal amounts written differently (118 and 118.00) are no change."""
    out = {}
    for f in HEADER_FIELD_NAMES:
        a, b = getattr(old, f), getattr(new, f)
        if (a or None) != (b or None):
            out[f] = [None if v is None else str(v) for v in (a, b)]
    if [i.model_dump() for i in old.line_items] != [i.model_dump() for i in new.line_items]:
        out["line_items"] = [f"{len(old.line_items)} lines", f"{len(new.line_items)} lines"]
    return out


class Store:
    def __init__(self, path: str | Path = "invoiceguard.db"):
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)
            self._migrate(c)

    @staticmethod
    def _migrate(c: sqlite3.Connection) -> None:
        """Add columns introduced after the first release; existing rows keep their data."""
        have = {r["name"] for r in c.execute("PRAGMA table_info(invoices)")}
        for name, decl in NEW_COLUMNS.items():
            if name not in have:
                c.execute(f"ALTER TABLE invoices ADD COLUMN {name} {decl}")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # --- activity log -------------------------------------------------------------------------------
    @staticmethod
    def _log(c: sqlite3.Connection, invoice_id: int, kind: str, **detail) -> None:
        c.execute("INSERT INTO events (invoice_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                  (invoice_id, _now(), kind, json.dumps(detail, default=str)))

    def events(self, invoice_id: int | None = None, limit: int = 200) -> list[dict]:
        """Log entries of one invoice, oldest first; without an id the newest entries of all invoices, newest first."""
        with self._conn() as c:
            if invoice_id is None:
                rows = c.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM events WHERE invoice_id=? ORDER BY id", (invoice_id,)).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail"])} for r in rows]

    def add_note(self, invoice_id: int, text: str) -> None:
        if text.strip():
            with self._conn() as c:
                self._log(c, invoice_id, "note", text=text.strip())

    # --- settings ---------------------------------------------------------------------------------
    def get_setting(self, key: str) -> str:
        with self._conn() as c:
            row = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else DEFAULT_SETTINGS.get(key, "")

    def settings(self) -> dict[str, str]:
        return {k: self.get_setting(k) for k in DEFAULT_SETTINGS}

    def set_setting(self, key: str, value: str) -> None:
        if key not in DEFAULT_SETTINGS:
            raise KeyError(key)
        if key == "payment_terms_days" and not (value.isdigit() and 0 <= int(value) <= 365):
            raise ValueError("payment terms must be a whole number of days between 0 and 365")
        with self._conn() as c:
            c.execute("INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (key, value))

    def _default_due(self, invoice_date: date | None) -> str | None:
        if invoice_date is None:
            return None
        return (invoice_date + timedelta(days=int(self.get_setting("payment_terms_days")))).isoformat()

    def add(self, file_name: str, inv: Invoice, result: dict, ocr_text: str) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO invoices (file_name, created_at, vendor_gstin, vendor_name, invoice_number, invoice_date,"
                " grand_total, invoice_json, result_json, ocr_text, due_date) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (file_name, _now(), inv.vendor_gstin, inv.vendor_name,
                 inv.invoice_number, inv.invoice_date.isoformat() if inv.invoice_date else None,
                 str(inv.grand_total) if inv.grand_total is not None else None, inv.model_dump_json(),
                 json.dumps(result, default=str), ocr_text, self._default_due(inv.invoice_date)))
            self._log(c, int(cur.lastrowid), "checked", **_found(result))
            return int(cur.lastrowid)

    def update(self, invoice_id: int, inv: Invoice, result: dict | None = None, status: str | None = None) -> None:
        old = self.get(invoice_id)
        sets = ["vendor_gstin=?", "vendor_name=?", "invoice_number=?", "invoice_date=?", "grand_total=?", "invoice_json=?"]
        vals: list = [inv.vendor_gstin, inv.vendor_name, inv.invoice_number,
                      inv.invoice_date.isoformat() if inv.invoice_date else None,
                      str(inv.grand_total) if inv.grand_total is not None else None, inv.model_dump_json()]
        if result is not None:
            sets.append("result_json=?")
            vals.append(json.dumps(result, default=str))
        if status is not None:
            if status not in ("pending", "approved", "rejected"):
                raise ValueError(status)
            sets.append("status=?")
            vals.append(status)
            if status != "approved":  # only approved invoices can be paid
                sets.append("payment_status='unpaid', paid_on=NULL, payment_mode=NULL, payment_ref=NULL")
        # The due date follows the invoice date (a misread date gets corrected), unless it was changed by hand.
        if old is not None and old["due_date"] in (None, self._default_due(old["invoice"].invoice_date)):
            sets.append("due_date=?")
            vals.append(self._default_due(inv.invoice_date))
        with self._conn() as c:
            c.execute(f"UPDATE invoices SET {', '.join(sets)} WHERE id=?", (*vals, invoice_id))
            changed = changes(old["invoice"], inv) if old is not None else {}
            if changed:
                self._log(c, invoice_id, "corrected", changes=changed, **(_found(result) if result is not None else {}))
            elif (old is not None and status is None and (result or {}).get("checked_by_person")
                  and not old["result"].get("checked_by_person")):
                self._log(c, invoice_id, "confirmed")  # a person saved the values as they are
            if old is not None and status is not None:
                self._log_status(c, old, status)

    def _log_status(self, c: sqlite3.Connection, old: dict, status: str) -> None:
        if status != old["status"]:
            cleared = old["payment_status"] == "paid" and status != "approved"
            self._log(c, old["id"], "reopened" if status == "pending" else status, **({"payment_cleared": True} if cleared else {}))

    # --- payments ---------------------------------------------------------------------------------
    def mark_paid(self, invoice_id: int, paid_on: date, mode: str = "", reference: str = "") -> None:
        row = self.get(invoice_id)
        if row is None:
            raise KeyError(invoice_id)
        if row["status"] != "approved":
            raise ValueError("only approved invoices can be paid")
        with self._conn() as c:
            c.execute("UPDATE invoices SET payment_status='paid', paid_on=?, payment_mode=?, payment_ref=? WHERE id=?",
                      (paid_on.isoformat(), mode or None, reference or None, invoice_id))
            self._log(c, invoice_id, "paid", paid_on=paid_on.isoformat(), mode=mode, reference=reference)

    def mark_unpaid(self, invoice_id: int) -> None:
        row = self.get(invoice_id)
        with self._conn() as c:
            if row is not None and row["payment_status"] == "paid":
                self._log(c, invoice_id, "unpaid")
            c.execute("UPDATE invoices SET payment_status='unpaid', paid_on=NULL, payment_mode=NULL, payment_ref=NULL "
                      "WHERE id=?", (invoice_id,))

    def set_due_date(self, invoice_id: int, due: date | None) -> None:
        row, new = self.get(invoice_id), due.isoformat() if due else None
        with self._conn() as c:
            c.execute("UPDATE invoices SET due_date=? WHERE id=?", (new, invoice_id))
            if row is not None and row["due_date"] != new:
                self._log(c, invoice_id, "due_date", due_date=new)

    # --- original documents -----------------------------------------------------------------------
    def save_document(self, invoice_id: int, file_name: str, data: bytes) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO documents (invoice_id, file_name, data) VALUES (?, ?, ?)",
                      (invoice_id, file_name, data))

    def get_document(self, invoice_id: int) -> tuple[str, bytes] | None:
        with self._conn() as c:
            row = c.execute("SELECT file_name, data FROM documents WHERE invoice_id=?", (invoice_id,)).fetchone()
        return (row["file_name"], bytes(row["data"])) if row else None

    def delete(self, invoice_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM documents WHERE invoice_id=?", (invoice_id,))
            c.execute("DELETE FROM events WHERE invoice_id=?", (invoice_id,))
            c.execute("DELETE FROM invoices WHERE id=?", (invoice_id,))

    def set_status(self, invoice_id: int, status: str) -> None:
        if status not in ("pending", "approved", "rejected"):
            raise ValueError(status)
        old = self.get(invoice_id)
        with self._conn() as c:
            c.execute("UPDATE invoices SET status=? WHERE id=?", (status, invoice_id))
            if old is not None:
                self._log_status(c, old, status)
            if status != "approved":  # only approved invoices can be paid
                c.execute("UPDATE invoices SET payment_status='unpaid', paid_on=NULL, payment_mode=NULL, payment_ref=NULL "
                          "WHERE id=?", (invoice_id,))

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
