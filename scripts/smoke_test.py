"""Live smoke test: start the real API and the Streamlit UI, send the sample files, record what happens.

Usage: python scripts/smoke_test.py [--model models/layoutlmv3-invoice] [--out reports/smoke_test.json]
Uses its own temporary database and ports 8765 (API) / 8766 (UI); stops both servers when done.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

SAMPLES = Path("samples")
EXPECT = {  # sample -> issue codes it must raise (and nothing that is an error, for the clean ones)
    "01_clean_invoice.png": set(),
    "02_phone_photo_with_qr.jpg": set(),
    "03_wrong_total.jpg": {"TOTAL_MISMATCH"},
    "04_invalid_gstin.png": {"INVALID_GSTIN"},
    "05_unseen_layout.jpg": None,  # reported, no fixed expectation
    "06_same_invoice_as_pdf.pdf": {"DUPLICATE"},
}


def wait(url: str, seconds: int = 180) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            if httpx.get(url, timeout=3).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/layoutlmv3-invoice")
    ap.add_argument("--out", default="reports/smoke_test.json")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="invoiceguard_smoke_"))
    env = {**os.environ, "MODEL_DIR": args.model, "DATABASE_PATH": str(tmp / "smoke.db"), "PYTHONPATH": "src"}
    out = {"model": args.model, "time": time.strftime("%Y-%m-%d %H:%M"), "api": {}, "ui": {}, "passed": False}
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "invoiceguard.api.main:app", "--port", "8765"], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/invoiceguard/ui/app.py", "--server.port", "8766",
                           "--server.headless", "true"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = True
    try:
        base = "http://127.0.0.1:8765"
        if not wait(base + "/health"):
            raise RuntimeError("API did not start")
        out["api"]["health"] = httpx.get(base + "/health").json()
        uploads = []
        for name, expect in EXPECT.items():
            with open(SAMPLES / name, "rb") as f:
                r = httpx.post(base + "/extract", files={"file": (name, f)}, timeout=300)
            r.raise_for_status()
            d = r.json()
            codes = sorted({i["code"] for i in d["issues"]})
            passed = True if expect is None else (expect <= set(codes) if expect else
                                                   not any(i["severity"] == "error" for i in d["issues"]))
            ok &= passed
            uploads.append({"file": name, "issues": codes, "qr": d["qr_status"], "needs_review": d["needs_review"],
                            "review_fields": d["review_fields"], "seconds": d["timings"]["total_s"],
                            "expected": sorted(expect) if expect else ("no errors" if expect == set() else "report only"),
                            "passed": passed})
            if name == "01_clean_invoice.png":
                first_id = d["invoice_id"]
        out["api"]["uploads"] = uploads
        approve = httpx.post(f"{base}/invoices/{first_id}/approve")
        csv = httpx.get(base + "/export.csv")
        out["api"]["approve_status"] = approve.status_code
        out["api"]["export_csv_rows"] = max(0, len(csv.text.strip().splitlines()) - 1)
        ok &= approve.status_code == 200 and csv.status_code == 200 and out["api"]["export_csv_rows"] >= 1
        ui_ok = wait("http://127.0.0.1:8766/_stcore/health", 120)
        out["ui"]["health"] = "ok" if ui_ok else "no answer"
        ok &= ui_ok
    except Exception as e:  # recorded, not hidden
        out["error"] = f"{type(e).__name__}: {e}"
        ok = False
    finally:
        for p in (api, ui):
            p.terminate()
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
    out["passed"] = bool(ok)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
