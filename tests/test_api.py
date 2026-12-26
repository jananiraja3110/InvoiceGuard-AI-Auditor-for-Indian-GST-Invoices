"""API end to end with the rules extractor (no model needed) on a rendered invoice image."""

import random
from datetime import date

import pytest
from fastapi.testclient import TestClient

from invoiceguard.synth.catalog import make_party, make_vendor
from invoiceguard.synth.generator import make_invoice
from invoiceguard.synth.render import render


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no-model"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "api.db"))
    from invoiceguard.api import main

    main.pipeline.cache_clear()
    yield TestClient(main.app)
    main.pipeline.cache_clear()


@pytest.fixture()
def invoice_png(tmp_path):
    rng = random.Random(5)
    inv = make_invoice(rng, make_vendor(rng, "T1"), make_party(rng), date(2026, 7, 10), qr_prob=0)
    img, _ = render(inv)
    path = tmp_path / "invoice.png"
    img.save(path)
    return path, inv


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["extractor"] == "rules"


def test_upload_review_approve_export(client, invoice_png):
    path, gen = invoice_png
    with open(path, "rb") as f:
        r = client.post("/extract", files={"file": ("invoice.png", f, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    inv_id = body["invoice_id"]
    assert body["invoice"]["vendor_gstin"] == gen.vendor.gstin
    assert body["invoice"]["grand_total"] == str(gen.total)

    # second upload of the same file is caught as a duplicate
    with open(path, "rb") as f:
        r2 = client.post("/extract", files={"file": ("invoice-again.png", f, "image/png")})
    assert any(i["code"] == "DUPLICATE" for i in r2.json()["issues"])

    corrected = body["invoice"] | {"vendor_name": "Corrected Name"}
    r3 = client.put(f"/invoices/{inv_id}", json=corrected)
    assert r3.status_code == 200 and r3.json()["invoice"]["vendor_name"] == "Corrected Name"
    assert client.post(f"/invoices/{inv_id}/approve").json()["status"] == "approved"
    csv_text = client.get("/export.csv").text
    assert "Corrected Name" in csv_text and gen.number in csv_text
    assert client.get("/invoices", params={"status": "approved"}).json()[0]["invoice_id"] == inv_id


def test_activity_log_of_an_invoice(client, invoice_png):
    with open(invoice_png[0], "rb") as f:
        inv_id = client.post("/extract", files={"file": ("invoice.png", f, "image/png")}).json()["invoice_id"]
    client.post(f"/invoices/{inv_id}/reject")
    log = client.get(f"/invoices/{inv_id}/events")
    assert log.status_code == 200 and [e["kind"] for e in log.json()] == ["checked", "rejected"]
    assert client.get("/invoices/999/events").status_code == 404


def test_rejects_unsupported_file(client):
    r = client.post("/extract", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_unknown_invoice_404(client):
    assert client.get("/invoices/999").status_code == 404


def test_payables_flow(client, invoice_png):
    path, gen = invoice_png
    with open(path, "rb") as f:
        inv_id = client.post("/extract", files={"file": ("invoice.png", f, "image/png")}).json()["invoice_id"]
    doc = client.get(f"/invoices/{inv_id}/document")
    assert doc.status_code == 200 and doc.content == path.read_bytes() and doc.headers["content-type"] == "image/png"

    # pending: not payable yet, shown as awaiting review
    assert client.post(f"/invoices/{inv_id}/pay", json={"paid_on": "2026-08-01"}).status_code == 409
    p = client.get("/payables", params={"today": "2026-08-15"}).json()
    assert p["totals"]["unpaid_total"] == "0" and p["suppliers"][0]["awaiting_review_count"] == 1

    client.post(f"/invoices/{inv_id}/approve")
    p = client.get("/payables", params={"today": "2026-08-15"}).json()  # due 2026-08-09 with 30-day terms
    assert p["totals"]["unpaid_total"] == str(gen.total) and p["totals"]["overdue_count"] == 1
    assert p["suppliers"][0]["invoices"][0]["days_overdue"] == 6
    assert p["aging"]["1-30 days overdue"] == str(gen.total)

    r = client.put(f"/invoices/{inv_id}/due-date", json={"due_date": "2026-09-01"})
    assert r.json()["due_date"] == "2026-09-01"
    assert client.post(f"/invoices/{inv_id}/pay", json={"paid_on": "2026-08-20", "mode": "Bitcoin"}).status_code == 422
    r = client.post(f"/invoices/{inv_id}/pay", json={"paid_on": "2026-08-20", "mode": "NEFT", "reference": "UTR123"})
    assert r.status_code == 200 and r.json()["payment_status"] == "paid" and r.json()["payment_ref"] == "UTR123"
    assert client.get("/payables", params={"today": "2026-08-25"}).json()["totals"]["unpaid_total"] == "0"
    assert client.post(f"/invoices/{inv_id}/unpay").json()["payment_status"] == "unpaid"

    g = client.get("/gst-summary").json()
    assert g[0]["month"] == "2026-07" and g[0]["grand_total"] == str(gen.total)

    assert client.put("/settings", json={"payment_terms_days": "abc"}).status_code == 422
    assert client.put("/settings", json={"company_name": " Ravi & Co "}).json()["company_name"] == "Ravi & Co"
    assert client.delete(f"/invoices/{inv_id}").json()["deleted"] is True
    assert client.get(f"/invoices/{inv_id}").status_code == 404
