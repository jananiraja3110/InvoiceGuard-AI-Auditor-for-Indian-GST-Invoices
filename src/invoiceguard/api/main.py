"""FastAPI service. Run with: uvicorn invoiceguard.api.main:app --reload

Endpoints
  GET  /health                     service status and which extractor is loaded
  POST /extract                    upload a PDF/image -> extracted invoice + issues (stored as pending)
  GET  /invoices[?status=]         list stored invoices
  GET  /invoices/{id}              one invoice with its audit result
  PUT  /invoices/{id}              save reviewer corrections (re-runs every check)
  POST /invoices/{id}/approve      mark approved (included in exports)
  POST /invoices/{id}/reject       mark rejected
  GET  /invoices/{id}/document     the original uploaded file
  DELETE /invoices/{id}            delete an invoice and its file
  POST /invoices/{id}/pay          record payment of an approved invoice (paid_on, mode, reference)
  POST /invoices/{id}/unpay        undo a recorded payment
  PUT  /invoices/{id}/due-date     change the due date
  GET  /payables                   amount owed per supplier, overdue, ageing and headline totals
  GET  /gst-summary                input tax (CGST/SGST/IGST) on approved invoices by month
  GET  /settings | PUT /settings   company name and GSTIN, payment terms
  GET  /export.csv | /export.xlsx  approved invoices, one row per line item
  POST /validate                   validate an invoice JSON without storing it
"""

from __future__ import annotations

import mimetypes
import os
import tempfile
from datetime import date
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from invoiceguard import __version__, payables
from invoiceguard.storage import PAYMENT_MODES
from invoiceguard.pipeline import AuditPipeline
from invoiceguard.schemas import Invoice, Issue
from invoiceguard.validation import validate_invoice

app = FastAPI(title="InvoiceGuard", version=__version__,
              description="AI invoice auditor for Indian GST invoices: extraction, validation, duplicate and price-anomaly checks.")

ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
MAX_BYTES = 15 * 1024 * 1024


@lru_cache(maxsize=1)
def pipeline() -> AuditPipeline:
    return AuditPipeline(model_dir=os.getenv("MODEL_DIR", "models/layoutlmv3-invoice"),
                         db_path=os.getenv("DATABASE_PATH", "invoiceguard.db"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "extractor": pipeline().extractor_name}


@app.post("/extract")
async def extract(file: UploadFile) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Use PDF or an image.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File larger than 15 MB")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            # OCR and the model take seconds: run them off the event loop so other requests are served meanwhile.
            result = await run_in_threadpool(pipeline().process_file, path, file_name=file.filename)
        except Exception as e:  # unreadable file, corrupt PDF, ...
            raise HTTPException(422, f"Could not process the file: {e}") from e
    return result.to_dict()


def _get(invoice_id: int) -> dict:
    row = pipeline().store.get(invoice_id)
    if row is None:
        raise HTTPException(404, "Invoice not found")
    return row


def _public(row: dict) -> dict:
    return {"invoice_id": row["id"], "file_name": row["file_name"], "status": row["status"], "created_at": row["created_at"],
            "due_date": row["due_date"], "payment_status": row["payment_status"], "paid_on": row["paid_on"],
            "payment_mode": row["payment_mode"], "payment_ref": row["payment_ref"],
            "invoice": row["invoice"].model_dump(mode="json"), **row["result"]}


@app.get("/invoices")
def list_invoices(status: str | None = None) -> list[dict]:
    return [_public(r) for r in pipeline().store.list(status)]


@app.get("/invoices/{invoice_id}")
def get_invoice(invoice_id: int) -> dict:
    return _public(_get(invoice_id))


@app.put("/invoices/{invoice_id}")
def correct_invoice(invoice_id: int, invoice: Invoice) -> dict:
    _get(invoice_id)
    return pipeline().save_corrections(invoice_id, invoice)


@app.post("/invoices/{invoice_id}/approve")
def approve(invoice_id: int) -> dict:
    _get(invoice_id)
    pipeline().store.set_status(invoice_id, "approved")
    return {"invoice_id": invoice_id, "status": "approved"}


@app.post("/invoices/{invoice_id}/reject")
def reject(invoice_id: int) -> dict:
    _get(invoice_id)
    pipeline().store.set_status(invoice_id, "rejected")
    return {"invoice_id": invoice_id, "status": "rejected"}


@app.get("/invoices/{invoice_id}/document")
def get_document(invoice_id: int) -> Response:
    _get(invoice_id)
    doc = pipeline().store.get_document(invoice_id)
    if doc is None:
        raise HTTPException(404, "No original file stored for this invoice")
    name, data = doc
    return Response(data, media_type=mimetypes.guess_type(name)[0] or "application/octet-stream",
                    headers={"Content-Disposition": f'inline; filename="{Path(name).name}"'})


@app.get("/invoices/{invoice_id}/events")
def get_events(invoice_id: int) -> list[dict]:
    """The activity log: checks, corrections, approval and payments, oldest first."""
    _get(invoice_id)
    return pipeline().store.events(invoice_id)


@app.delete("/invoices/{invoice_id}")
def delete_invoice(invoice_id: int) -> dict:
    _get(invoice_id)
    pipeline().store.delete(invoice_id)
    return {"invoice_id": invoice_id, "deleted": True}


class Payment(BaseModel):
    paid_on: date
    mode: str = ""
    reference: str = ""


@app.post("/invoices/{invoice_id}/pay")
def pay(invoice_id: int, payment: Payment) -> dict:
    _get(invoice_id)
    if payment.mode and payment.mode not in PAYMENT_MODES:
        raise HTTPException(422, f"mode must be one of {PAYMENT_MODES}")
    try:
        pipeline().store.mark_paid(invoice_id, payment.paid_on, payment.mode, payment.reference)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return _public(_get(invoice_id))


@app.post("/invoices/{invoice_id}/unpay")
def unpay(invoice_id: int) -> dict:
    _get(invoice_id)
    pipeline().store.mark_unpaid(invoice_id)
    return _public(_get(invoice_id))


class DueDate(BaseModel):
    due_date: date | None


@app.put("/invoices/{invoice_id}/due-date")
def set_due_date(invoice_id: int, body: DueDate) -> dict:
    _get(invoice_id)
    pipeline().store.set_due_date(invoice_id, body.due_date)
    return _public(_get(invoice_id))


def _money(v):
    return str(v) if v is not None else None


@app.get("/payables")
def get_payables(today: date | None = None) -> dict:
    today = today or date.today()
    rows = pipeline().store.list()
    sups = [{"supplier": s.supplier, "supplier_gstin": s.supplier_gstin, "approved_total": _money(s.approved_total),
             "paid_total": _money(s.paid_total), "unpaid_total": _money(s.unpaid_total),
             "overdue_total": _money(s.overdue_total), "unpaid_count": s.unpaid_count, "overdue_count": s.overdue_count,
             "awaiting_review_total": _money(s.awaiting_review_total), "awaiting_review_count": s.awaiting_review_count,
             "next_due": s.next_due.isoformat() if s.next_due else None,
             "invoices": [{"invoice_id": p.invoice_id, "invoice_number": p.invoice_number, "amount": _money(p.amount),
                           "invoice_date": p.invoice_date.isoformat() if p.invoice_date else None,
                           "due_date": p.due_date.isoformat() if p.due_date else None, "payment_status": p.payment_status,
                           "days_overdue": p.days_overdue(today)} for p in s.invoices]}
            for s in payables.supplier_summaries(rows, today)]
    totals = {k: (_money(v) if k.endswith("_total") else v) for k, v in payables.totals(rows, today).items()}
    return {"today": today.isoformat(), "totals": totals, "suppliers": sups,
            "aging": {k: _money(v) for k, v in payables.aging(rows, today).items()}}


@app.get("/gst-summary")
def gst_summary() -> list[dict]:
    return [{k: (v if k in ("month", "invoices") else _money(v)) for k, v in m.items()}
            for m in payables.gst_summary(pipeline().store.list())]


@app.get("/settings")
def get_settings() -> dict:
    return pipeline().store.settings()


@app.put("/settings")
def put_settings(values: dict[str, str]) -> dict:
    store = pipeline().store
    try:
        for k, v in values.items():
            store.set_setting(k, v.strip())
    except (KeyError, ValueError) as e:
        raise HTTPException(422, f"Invalid setting: {e}") from e
    return store.settings()


@app.get("/export.csv")
def export_csv() -> Response:
    return Response(pipeline().store.export_csv(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=approved_invoices.csv"})


@app.get("/export.xlsx")
def export_xlsx() -> Response:
    return Response(pipeline().store.export_excel(),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": "attachment; filename=approved_invoices.xlsx"})


@app.post("/validate", response_model=list[Issue])
def validate(invoice: Invoice) -> list[Issue]:
    """Validate an already-extracted invoice without storing it."""
    return validate_invoice(invoice)
