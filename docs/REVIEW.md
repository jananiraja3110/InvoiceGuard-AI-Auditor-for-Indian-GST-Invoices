# InvoiceGuard: project review

Status on 26 Dec 2026: complete. Model v2 is trained and in use, both models were evaluated on the same test data,
173 tests pass, lint is clean, and the live smoke test (API + app + six sample files) passes.
A plain-language report with images of every layout is in [project_report.html](project_report.html).

## What was built

- A synthetic GST invoice generator with phone-photo damage, e-invoice QR codes and seeded errors: 1,940 invoices.
  - Layouts: T1–T5 (fixed, training), TR (randomly varied, training only, added for v2), T6 and T7 (held out).
- An OCR pipeline (RapidOCR, PyMuPDF for digital PDFs) with label alignment from the generator's ground truth.
- A fine-tuned LayoutLMv3-base token classifier (16 labels) trained on the laptop GPU, and a keyword-rules baseline.
- GST validation (GSTIN checksum, line and total arithmetic, CGST/SGST/IGST rules), an e-invoice QR cross-check,
  duplicate detection and price-anomaly detection.
- Confidence-based review routing, a SQLite store, a FastAPI service, CSV/Excel export and a Dockerfile.
- A Streamlit app with eight pages (dashboard, scan, review, all invoices, payments, suppliers, GST summary, settings) in one
  dark teal design. The review screen shows the original, the fields with the AI's confidence, which checks ran and how they
  ended, and an activity log of every step.
- Multi-page PDFs (up to 10 pages) are read as one invoice.
- `scripts/evaluate.py` (accuracy and audit), `scripts/smoke_test.py` (live app test) and `scripts/make_report.py` (HTML report).

## Headline results (synthetic data, model v2)

| Field F1 | v2 (in use) | v1 | Rules |
|---|---|---|---|
| Seen layouts (clean / photo) | 99.9% / 98.9% | 99.9% / 98.9% | 72.7% / 62.8% |
| Unseen layout T6 (clean / photo) | 93.9% / 89.6% | 77.7% / 75.1% | 30.7% / 30.6% |
| Unseen layout T7 (clean / photo) | 98.5% / 95.7% | 96.7% / 94.0% | 16.2% / 9.5% |

- **Review routing (v2):**
  - Seen layouts: 50.0% (clean) and 71.2% (photo) of invoices go to a person. Fields accepted without review are 100% correct.
  - T6: 96.7% / 93.3% go to a person; accepted fields 99.8% / 97.7% correct.
  - T7: 58.3% / 83.3% go to a person; accepted fields 100% / 99.8% correct.
- **Audit stream (end to end, v2):**
  - Wrong totals: 19/19 caught. Wrong line amounts: 12/12. Invalid GSTINs: 10/12. False alarms on clean invoices: 6.1% (v1: 9.1%).
  - QR codes decoded: 74/74.
  - Duplicates: 100% precision, 100% recall (v1: 92.9%), no recurring invoice flagged.
  - Price jumps: 100% precision, 92.3% recall (v1: 84.6%).

## Problems found and fixed

1. **The first review design sent every invoice to a person.**
   - Cause: the model's label probability is high even when OCR misread a character, so the single threshold that met
     99.5% accuracy on validation was 0.995, and nearly every invoice had a field below it.
   - Fix: field confidence = weakest word's label probability × OCR recognition score, with one threshold per field and
     QR-confirmed values accepted. Chosen by 2-fold cross-validation on the validation split only.
2. **v1 learned positions, not meaning** (T6 field F1 75%, GSTINs mostly wrong).
   - Fix: a randomly varied training layout (TR). Every invoice moves its blocks, changes its label words, sizes and
     table column order. Its word lists exclude every word used by the held-out layouts (checked by an assertion).
   - Fairness: the new data has its own seed, so the original splits stayed byte-identical. A second held-out layout,
     T7, was written before v2 was trained. The keep rule (validation entity F1 ≥ 0.9976) was fixed before training.
     v2 scored 1.0000 and was kept.
3. **Only page 1 of a PDF was read.** Now every page is read: header from the first page, items from all pages, totals
   from the last page; pages that disagree on invoice number or supplier GSTIN raise `PAGES_DISAGREE`.
4. **Windows Smart App Control once blocked a `pyarrow` DLL** needed only by the MiniLM comparison, crashing the
   evaluation. The comparison is now optional and the report says when it was skipped. It ran in the final evaluation.
5. Earlier bugs: random bank numbers from Python's `hash()`, merged OCR tokens (`GSTIN:08…`), dates lost in label
   alignment, `0`/`O` in GSTIN check characters, QR codes not decoding on clean renders, wrong audit ground truth for
   recurring copies of erroneous invoices, OCR thread oversubscription.
6. **Item lines were wrong in webcam pictures** (Full HD: 4 of 18 lines right on four sample invoices).
   - Cause: a webcam picture is wide, so an upright page fills only its middle. The model also uses positions, and took
     the amount column for the price. The first camera test compared only the header fields, so it did not show this.
   - Fix: the page is found by its text, cut out and enlarged before it is read. Now 18 of 18 lines and 31 of 31 header
     fields are the same as from the full-size file. Upright pages are read as before: old and new code gave the same
     result on all 740 stored validation, test and audit pages, so the numbers above did not change
     (measurements for points 6 and 8: `reports/webcam_and_speed.json`).
7. **Amounts as people write them in India were misread:** "10 Nos" as 100, "5 PCS" as 55, "500/-" not at all. The
   generator never prints them, so no accuracy test showed it. Units and "/-" are now left out, and two numbers in one
   cell are never joined into one.
8. **The same page took 4 seconds or 45.** Windows can move a program without a window to the slow cores of newer Intel
   processors, where the OCR threads wait for each other. The app now asks for normal speed for its own process.

## Weak points (honest)

- **Supplier GSTIN on a new layout.** v2 reads it on 10% of T6 photos (where it is printed only in the footer) and 63%
  of T7 photos. That is lower than v1's 87% on T7, even though v2 is better on buyer GSTIN (0→67% T6, 88→98% T7),
  invoice number and date. A missing or doubtful GSTIN always goes to a person, and the QR cross-check catches a wrong
  one when a QR is printed. Only 10% (T6) and 48% (T7 photo) of unseen-layout invoices have every header field right.
- **T6 is only partly blind for v2,** because TR was added after seeing v1 fail on T6. T7 is the honest number.
- **Auto-accept accuracy on T6 photos is 97.7%,** below the 99.5% target set on seen layouts.
- **A webcam below Full HD is not good enough:** at 720p only 6 of 18 item lines and 28 of 31 header fields were right.
  The app warns about it. The camera was tested with simulated webcam pictures, not with a real camera.
- **Synthetic data only:** `data/real_test/` is empty. Accuracy on real invoices is unknown and will be lower.
- **Not done:**
  - QR signature verification.
  - Splitting a PDF that holds several different invoices (it is flagged, not split).
  - Building the Docker image (Docker is not installed on this laptop).
  - The Claude LLM baseline: implemented, but needs an Anthropic Console account and costs money. To run it:
    `ant auth login   # or set ANTHROPIC_API_KEY`, then `python scripts/evaluate.py --llm 50`.
- **Licence:** the LayoutLMv3 weights are CC BY-NC-SA 4.0, which is fine for a portfolio and not for commercial use.

## Suggested next steps

1. Collect and label 50–100 real invoices for `data/real_test/` and report on them.
2. Vary where the supplier GSTIN appears in TR (for example under the signature or in a side panel), then test on a
   new held-out layout. Do not tune on T6 or T7.
3. Build and test the Docker image.

## Resume bullet

**InvoiceGuard – AI Auditor for Indian GST Invoices.** Fine-tuned LayoutLMv3 on 1,200 synthetic invoices on a laptop
GPU, reaching 98.9% field F1 on phone photos against 62.8% for a rules baseline. Procedural layout augmentation raised
accuracy on a blind, never-seen layout to 95.7% (rules: 9.5%). Designed OCR-aware confidence routing that cut human
review from 100% to 50–71% of invoices with 100% accuracy on auto-accepted fields. Added GST checks, e-invoice QR
cross-checks, duplicate detection (100% precision and recall) and price-anomaly detection, served through FastAPI and a
Streamlit review UI.
