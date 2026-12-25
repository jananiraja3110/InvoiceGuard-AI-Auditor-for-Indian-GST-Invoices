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


def test_rejects_unsupported_file(client):
    r = client.post("/extract", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_unknown_invoice_404(client):
    assert client.get("/invoices/999").status_code == 404
