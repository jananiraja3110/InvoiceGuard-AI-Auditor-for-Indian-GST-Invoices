"""FastAPI service. Run with: uvicorn invoiceguard.api.main:app --reload

Endpoints
  GET  /health                     service status and which extractor is loaded
  POST /extract                    upload a PDF/image -> extracted invoice + issues (stored as pending)
  GET  /invoices[?status=]         list stored invoices
  GET  /invoices/{id}              one invoice with its audit result
  PUT  /invoices/{id}              save reviewer corrections (re-runs every check)
  POST /invoices/{id}/approve      mark approved (included in exports)
  POST /invoices/{id}/reject       mark rejected
  GET  /export.csv | /export.xlsx  approved invoices, one row per line item
  POST /validate                   validate an invoice JSON without storing it
"""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from invoiceguard import __version__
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
