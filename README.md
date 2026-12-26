# InvoiceGuard

**AI invoice auditor for Indian GST invoices.** You upload an invoice PDF or a phone photo. InvoiceGuard reads it with a fine-tuned LayoutLMv3 model and checks the GST maths and the GSTIN checksum. It cross-checks the e-invoice QR code, catches duplicate invoices and unusual prices, and sends doubtful fields to a person for review. Approved invoices export to CSV or Excel.

It is an audit and data-entry assistant. It does not file GST returns or give tax advice.

![The review screen: the original invoice, the fields the AI read with its confidence, the checks, the activity timeline and the action bar](docs/img/app_review.jpg)

See [docs/project_report.html](docs/project_report.html) for a plain-language report with images of every layout, all
tests and all results, and [docs/architecture.html](docs/architecture.html) for a diagram of the whole workflow (open them in a browser).

## Results

Measured by `scripts/evaluate.py` on synthetic test invoices through real OCR. Nothing was tuned on the test sets. Full report: [reports/results.md](reports/results.md).
The app uses model **v2**, trained on layouts T1–T5 plus 600 invoices with randomly varied layouts (TR). v1 (T1–T5 only) is kept in `models/layoutlmv3-invoice-v1` and its results in `reports/eval_v1/`.

**Extraction, field F1**

| Test set | v2 (in use) | v1 | Keyword rules | OCR ceiling (oracle) |
|---|---|---|---|---|
| Seen layouts, clean | 99.9% | 99.9% | 72.7% | 99.9% |
| Seen layouts, phone photo | 98.9% | 98.9% | 62.8% | 98.9% |
| Unseen layout T6, clean | 93.9% | 77.7% | 30.7% | 100.0% |
| Unseen layout T6, phone photo | 89.6% | 75.1% | 30.6% | 98.8% |
| Unseen layout T7, clean | 98.5% | 96.7% | 16.2% | 100.0% |
| Unseen layout T7, phone photo | 95.7% | 94.0% | 9.5% | 97.7% |

T7 was written before v2 was trained and is the fully blind test. T6 is only partly blind for v2, because the random layouts were added after seeing v1 fail on T6.
The weak point is the **supplier GSTIN on a new layout**: v2 gets it right on 10% of T6 photos (printed only in the footer) and 63% of T7 photos (v1: 87%), while the buyer GSTIN improved from 0% to 67% (T6) and 88% to 98% (T7). A missing or doubtful GSTIN always goes to a person, and the e-invoice QR cross-check catches a wrong one when a QR is printed.

**Human review routing** (per-field thresholds on label probability × OCR score, chosen on validation for 99.5% accuracy)

| Test set | Invoices sent to a person | Fields auto-accepted | Accuracy of auto-accepted fields |
|---|---|---|---|
| Seen layouts, clean | 50.0% | 93.2% | 100.0% |
| Seen layouts, photo | 71.2% | 88.7% | 100.0% |
| Unseen layout T6, clean | 96.7% | 88.1% | 99.8% |
| Unseen layout T6, photo | 93.3% | 80.2% | 97.7% |
| Unseen layout T7, clean | 58.3% | 92.4% | 100.0% |
| Unseen layout T7, photo | 83.3% | 83.9% | 99.8% |

The first design (one threshold on label probability) sent 100% of invoices to review; see the design comparison in the report.

**Audit stream** (240 photo invoices, end to end): wrong grand totals caught 19/19, wrong line amounts 12/12, invalid GSTINs 10/12; false alarms on 6.1% of clean invoices (v1: 9.1%). E-invoice QR decoded on 74/74 photos. Duplicates: 100% precision, 100% recall, 0 of 8 recurring look-alikes flagged (MiniLM embedding baseline: 60% / 43%, 3 of 8 flagged). Price jumps: robust median/MAD rule 100% precision, 92.3% recall (IsolationForest: 21.8% precision).

**Speed:** OCR 3.6 s per page (CPU); LayoutLMv3 0.14 s per page (RTX 3050 laptop GPU). On Windows the app asks for normal speed for its own process (`full_speed` in `ocr.py`), because Windows can move a program without a window to the slow cores: there one page took 22 to 45 s (`reports/webcam_and_speed.json`).

**Tests:** 173 automatic tests pass (`pytest`); the live smoke test (`scripts/smoke_test.py`) starts the API and the UI, uploads the six samples and checks every expected finding.

## How it works

```
PDF / photo
   │
   ├─ PDF with a text layer ─► PyMuPDF words (exact)
   └─ scan or photo ─────────► RapidOCR (ONNX, CPU) ─► words + boxes + page skew
                                   │
                                   ▼
             LayoutLMv3 token classifier (text + layout + image, 16 labels)
                                   │  per-word label + confidence
                                   ▼
             assemble: spans → fields, rows → line items (skew-aware),
             normalise amounts / dates / GSTIN (checksum-verified OCR repair)
                                   │
                                   ▼
   validation ── GSTIN checksum · qty × rate · Σ lines = taxable · CGST = SGST
                 intra- vs inter-state tax type · grand total · required fields
   e-invoice QR ─ decode and cross-check GSTINs, number, date, total
   duplicates ── vendor + invoice number + amount/date (fuzzy, OCR-tolerant)
   prices ────── robust z-score against the vendor's own price history
                                   │
                                   ▼
   review routing: low-confidence fields, missing fields and failed checks are flagged
   FastAPI service · Streamlit app (scan, review, payments, GST) · SQLite store · CSV/Excel export
```

| Part | Method | Where |
|---|---|---|
| OCR | RapidOCR (PP-OCR models on ONNX Runtime); PyMuPDF for digital PDFs | `src/invoiceguard/ocr.py` |
| Extraction | LayoutLMv3-base fine-tuned for token classification on OCR words | `extraction/layoutlm.py`, `scripts/train_layoutlm.py` |
| Baseline | Keyword and regex rules written from the training layouts | `extraction/rules.py` |
| LLM baseline | Claude vision extractor with a JSON schema (implemented, not run: no credentials) | `extraction/llm.py` |
| Confidence and review | Weakest word of each field, label probability × OCR score; per-field thresholds chosen on validation data; QR-confirmed values skip the test | `review.py`, `scripts/evaluate.py` |
| Validation | GSTIN mod-36 checksum, line/tax/total arithmetic, GST type rules | `validation/` |
| E-invoice QR | OpenCV QR decoding, payload parsing, field cross-check | `validation/qr.py` |
| Duplicates | Key-field matching with fuzzy vendor and invoice-number comparison; MiniLM embeddings as a comparison baseline | `detection/duplicates.py` |
| Price anomalies | Median/MAD robust z-score per vendor and item; IsolationForest as a comparison | `detection/anomaly.py` |
| Synthetic data | 5 fixed training layouts, a randomly varied training layout, 2 held-out layouts, photo degradation, e-invoice QR, seeded errors | `synth/` |

## Quick start

Python 3.11. All commands run from the project folder.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -e ".[ml,dev]"
pytest -q
```

The trained model (about 500 MB) and the generated data are not stored in git. Without a model the app still runs, using the keyword-rules reader. Reproduce the data, model and report (about 2 hours on a laptop with an RTX 3050; OCR on the CPU is the slow part):

```bash
python scripts/generate_data.py                      # synthetic invoices + gold labels -> data/synthetic/
python scripts/generate_extra.py                     # random-layout training set + held-out T7 tests (own seed)
python scripts/build_dataset.py --workers 4               # OCR + label alignment -> data/processed/
python scripts/build_dataset.py --workers 4 --splits train_extra test_unseen2_clean test_unseen2_photo
python scripts/train_layoutlm.py --train-splits train train_extra --reports reports/v2_training   # -> models/layoutlmv3-invoice/
python scripts/evaluate.py --training-log reports/v2_training/training_log.json                  # -> reports/results.md, .json
python scripts/smoke_test.py                         # live API + UI test -> reports/smoke_test.json
python scripts/camera_simulation.py                  # webcam-sized pictures vs full-size files -> reports/camera_simulation.json
python scripts/make_ai_sees.py && python scripts/make_report.py   # -> docs/project_report.html
python scripts/make_samples.py                       # demo files -> samples/
```

Run the service and the app:

```bash
uvicorn invoiceguard.api.main:app --port 8000        # API docs at http://localhost:8000/docs
streamlit run src/invoiceguard/ui/app.py             # the app at http://localhost:8501 (run from the project folder)
```

Without a trained model in `models/layoutlmv3-invoice/`, both fall back to the rules extractor (`/health` shows which one is loaded).

Try it with the files in `samples/`:

```bash
curl -F "file=@samples/03_wrong_total.jpg" http://localhost:8000/extract
```

## The app

![The dashboard with money owed, charts, latest invoices and recent activity](docs/img/app_dashboard.jpg)

Both pictures show the synthetic invoices from `samples/`.

| Page | What it does |
|---|---|
| Dashboard | Invoices waiting for review, unpaid, overdue, due in 7 days, paid this month; unpaid by supplier and ageing charts; how many invoices are clean; latest invoices and recent activity |
| Scan invoice | Upload PDFs/photos (several at once), take a photo with the camera, or try one of the sample invoices. One file opens in the full review screen; several files show one line each |
| Review queue | Pending invoices oldest first: the original (zoom, pages, download) next to the editable fields with the AI's confidence for each, the checks that passed, failed or could not run, the activity timeline and an internal note; reject, save, or save and approve. Rejected ones can be moved back |
| All invoices | Search and filter by status and payment, open any invoice in the same screen (read-only), export approved invoices to Excel/CSV, delete with confirmation |
| Payments | Owed per supplier, unpaid invoices by due date, record a payment (date, mode, UTR/cheque reference) for one invoice or all of a supplier's, change due dates, payment history with undo, CSV downloads |
| Suppliers | Spend, invoices, problems and duplicates per supplier; unit prices charged over time |
| GST summary | Taxable value, CGST, SGST, IGST per invoice month for approved invoices, to match with GSTR-2B |
| Settings | Company name and GSTIN (invoices billed to another GSTIN get `NOT_ADDRESSED_TO_US`), payment terms that set due dates, review thresholds, database backup |

Only approved invoices count as payable. Pending invoices are shown as "waiting for review" and rejected ones are never counted. Approving an invoice that still has an error (wrong total, duplicate, invalid GSTIN, ...) needs an explicit "Approve anyway" tick, and an approved invoice can be moved back to review (this clears its payment). Due dates are the invoice date plus the payment terms (30 days by default); they follow a corrected invoice date and can be changed per invoice.

**Checks and confidence.** "8/10 passed" counts only checks that really ran; for example, the QR check does not count when the page has no QR code (`checks.py`). The percentages are the AI's own scores. After a person saves the values they read "Checked" instead.

**Activity log.** Each step is stored with its time: checked, corrected (old and new value), approved, rejected, moved back, paid, due date changed, note. Invoices stored before this log existed say so instead of showing made-up times.

**Look.** One dark teal theme for all pages. Colours, font and chart colours are in `.streamlit/config.toml`; panels, gradients and rings are in `ui/assets/style.css`. It needs Streamlit 1.69 or newer.

**Camera.** Browsers allow the camera only on `localhost` or over HTTPS; on a phone the upload button also offers the camera. The app asks for 1080p and warns when a picture is smaller. A webcam picture is wide, so an upright page fills only its middle; the app finds the page, cuts it out and enlarges it before reading (`zoom_to_page` in `ocr.py`). In a simulated test (`scripts/camera_simulation.py`: 4 sample invoices placed in webcam-sized frames), 1080p pictures gave the same values as the full-size files for 31 of 31 header fields and 18 of 18 item lines, 720p for 28 of 31 and 6 of 18, and 480p for 5 of 31 and 0 of 18 (`reports/camera_simulation.json`). Real webcams also blur and catch glare, so with a small laptop camera a phone photo is the better choice.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status and which extractor is loaded |
| POST | `/extract` | Upload a PDF or image (≤ 15 MB). Returns the extracted invoice, issues, duplicates, price anomalies and the fields to review. Stored as pending |
| GET | `/invoices?status=` | List stored invoices |
| GET | `/invoices/{id}` | One invoice with its audit result |
| PUT | `/invoices/{id}` | Save reviewer corrections. Every check runs again |
| POST | `/invoices/{id}/approve` · `/reject` | Set the review status |
| GET | `/invoices/{id}/document` | The original uploaded file |
| GET | `/invoices/{id}/events` | The activity log of an invoice, oldest first |
| DELETE | `/invoices/{id}` | Delete an invoice and its file |
| POST | `/invoices/{id}/pay` | Record payment of an approved invoice: `paid_on`, `mode` (NEFT, RTGS, IMPS, UPI, Cheque, Cash, Other), `reference` |
| POST | `/invoices/{id}/unpay` | Undo a recorded payment |
| PUT | `/invoices/{id}/due-date` | Change the due date |
| GET | `/payables?today=` | Owed per supplier, overdue, ageing and headline totals |
| GET | `/gst-summary` | Input tax on approved invoices by month |
| GET · PUT | `/settings` | Company name and GSTIN, payment terms |
| GET | `/export.csv` · `/export.xlsx` | Approved invoices, one row per line item |
| POST | `/validate` | Validate invoice JSON without storing it |

Issue codes: `INVALID_GSTIN`, `OCR_REPAIRED`, `MISSING_FIELD`, `LINE_MISMATCH`, `TAXABLE_MISMATCH`, `GST_TYPE_CONFLICT`, `CGST_SGST_UNEQUAL`, `WRONG_GST_TYPE`, `TOTAL_MISMATCH`, `QR_MISMATCH`, `DUPLICATE`, `POSSIBLE_DUPLICATE`, `PRICE_ANOMALY`, `PAGES_DISAGREE`, `NOT_ADDRESSED_TO_US`.

## Docker

```bash
docker build -t invoiceguard .      # after training: the image copies models/layoutlmv3-invoice
docker run -p 8000:8000 invoiceguard
```

The image uses CPU-only PyTorch. The Dockerfile has not been built or tested on this machine because Docker is not installed here.

## Data

All training and test invoices are synthetic, generated by `src/invoiceguard/synth/`. No real financial data is used or committed.

- **Layouts.** T1–T5 are used for training and validation. TR (training only, v2) changes block positions, label wording, sizes and column order on every invoice; its word lists exclude every word of the held-out layouts. T6 and T7 are held out, each with its own arrangement and wording ("Document No.", "Assessable Value", "Central Tax"; "Voucher No", "Consignee GST Regn. No.", "Bill Amount").
- **Content.** Vendors and buyers get valid GSTINs (with checksums) from 10 states. There are 36 items with HSN codes and GST rates of 5/12/18/28%. Invoice-number and date formats vary per vendor, and amounts use Indian, plain or western grouping. Seven fonts are used.
- **Photo style.** Small rotation (±3°), scale and shift, uneven lighting, paper tint, noise, blur and JPEG compression (quality 35–75). Gold boxes are transformed with the image.
- **E-invoice QR.** On some templates the invoice carries a signed-JWT-style payload in the NIC e-invoice format. The signature is random.
- **Audit stream.** Invoices in arrival order for a set of vendors, with seeded wrong totals, wrong line amounts, invalid GSTINs, inflated prices, re-sent duplicates (as photos of the same invoice) and recurring look-alike invoices (hard negatives).

Splits: train 600, train_extra (TR) 600, val 100, test seen-layout clean 80 / photo 80, test T6 clean 60 / photo 60, test T7 clean 60 / photo 60, audit stream 240 (1,940 invoices). `scripts/generate_extra.py` makes train_extra and the T7 tests with its own seed, so the original splits are unchanged. See `data/README.md`.

## Project layout

```
src/invoiceguard/
  ocr.py              PDF/image -> words with boxes (PyMuPDF or RapidOCR), skew estimate, zoom to the page in webcam pictures
  extraction/         labels, LayoutLMv3 extractor, span/row assembly, normalisation, rules and LLM baselines
  validation/         GSTIN checksum, totals and GST rules, e-invoice QR decode + cross-check
  detection/          duplicate detection, price-anomaly detection
  pipeline.py         one invoice end to end: OCR -> extract -> checks -> review fields -> store
  checks.py           which checks ran and how each one ended ("8 of 10 passed")
  storage.py          SQLite store (invoices, original files, payments, activity log, settings), CSV/Excel export
  payables.py         owed per supplier, overdue ageing, monthly GST summary
  api/main.py         FastAPI service
  ui/app.py           Streamlit app entry point and navigation
  ui/app_pages/       dashboard, scan, review, invoices, payments, suppliers, gst, settings
  ui/workspace.py     the review screen: document, fields, checks, timeline, action bar
  ui/look.py          small HTML pieces (rings, timeline, labels); ui/assets/ has style.css and the logo
  ui/common.py        shared pieces: cached pipeline, ₹ formatting, uploads, payment dialogs
  synth/              synthetic invoice generator (layouts, degradation, QR, seeded errors)
scripts/              generate_data, generate_extra, build_dataset, train_layoutlm, evaluate, smoke_test, make_report, make_samples
tests/                pytest suite
reports/              results.md / results.json, training log
docs/                 PROJECT_PLAN.md, REVIEW.md
samples/              demo invoices (synthetic)
```

## Limitations

- **Synthetic data only.** No real invoices were available, so every number above comes from generated data. Real invoices have more layouts, stamps, handwriting, folds and multiple pages, so expect lower accuracy on them. `data/real_test/` is there for a real held-out set.
- **One held-out layout.** It tests generalisation to new wording and arrangement, but not to the full variety of real invoices.
- **Multi-page PDFs are read as one invoice** (up to 10 pages): header from the first page, line items from all pages, totals from the last page. If pages show different invoice numbers or supplier GSTINs, a `PAGES_DISAGREE` warning says the file may hold several invoices; splitting such files is not done.
- **Payments are recorded by hand.** The app does not connect to a bank, read bank details from invoices or handle part payments. There is no login: run it on a trusted computer or network.
- **QR signature not checked.** The e-invoice QR is decoded and compared field by field. Its signature is not verified against the NIC public key.
- **Licence.** The LayoutLMv3 weights are licensed CC BY-NC-SA 4.0. That is fine for a portfolio or for research, but not for commercial use. A commercial version would need a differently licensed model, such as LiLT or a Donut-style model trained from scratch.

More detail is in [reports/results.md](reports/results.md) and [docs/REVIEW.md](docs/REVIEW.md).
