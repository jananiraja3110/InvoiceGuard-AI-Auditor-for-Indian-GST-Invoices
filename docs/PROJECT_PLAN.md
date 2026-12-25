# InvoiceGuard — AI Invoice Auditor for Indian Small Businesses

> **Status (25 Dec 2026): complete, model v2 in use.** Report for everyone: [project_report.html](project_report.html) · Results: [reports/results.md](../reports/results.md) · Review: [REVIEW.md](REVIEW.md) · Architecture: [architecture.html](architecture.html)

## Problem

Small shops, startups, and CA firms receive many vendor invoices as PDFs and phone photos. People manually type the vendor, GSTIN, items, tax, and total into Excel or accounting software. This is slow, and mistakes or duplicate invoices are easy to miss.

## What it does

Upload invoice PDFs or phone photos. InvoiceGuard will:

- Extract vendor, GSTIN, invoice number, date, line items, HSN/SAC, taxable value, CGST, SGST, IGST, and grand total.
- Check that line items and tax calculations add up.
- Validate GSTIN format and checksum.
- Detect duplicate and near-duplicate invoices.
- Flag unusual prices compared with earlier invoices from the same vendor.
- Show low-confidence fields for human review and correction.
- Export approved records to CSV/Excel.

This is an audit and data-entry assistant. It does not file GST returns or give tax advice.

## Where the ML is

| Component | What is built | ML skill shown |
|---|---|---|
| Extraction | Fine-tuned LayoutLMv3 or Donut, compared against an LLM extractor and an OCR + rules baseline | Fine-tuning, transformers, model comparison |
| Confidence scoring | Per-field confidence; low-confidence fields go to human review | Calibration, threshold tuning |
| Duplicate detection | Embeddings + fuzzy matching for re-scanned or re-sent invoices | Embeddings, similarity search |
| Anomaly detection | Isolation Forest / statistical rules for unusual vendor prices | Classic unsupervised ML |
| Validation rules | Line totals, CGST+SGST vs IGST logic, GSTIN checksum | Domain logic an LLM cannot guarantee |
| Bonus | Decode the signed e-invoice QR code and cross-check extracted fields | Standout feature |

The headline result is **fine-tuned model vs. LLM vs. OCR + rules** on accuracy, cost per invoice, and latency.

## Tech stack

Python, PyTorch, Hugging Face Transformers, PaddleOCR or Tesseract, Pydantic, FastAPI, SQLite (Postgres later), Streamlit, Docker, pytest.

## Data

- Synthetic invoices: https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction (verify licence and contents before use), plus invoices generated from your own templates.
- 30–50 real-looking phone photos you take yourself, as a realistic held-out test set.
- Seeded errors: wrong totals, invalid GSTINs, duplicates, rotated and blurred images.

Never commit real financial data.

## Evaluation

- Field-level precision, recall, and F1.
- Exact-match accuracy for invoice number, GSTIN, date, and grand total.
- Percentage of seeded errors (wrong totals, duplicates, bad GSTINs) correctly flagged.
- Cost per invoice and processing time per invoice.
- Error analysis: where and why it fails.

## Plan (~5 weeks part-time)

| Week | Focus | Done when |
|---|---|---|
| 1 | OCR, extraction schema, LLM baseline | JSON output for synthetic invoices; first F1 number |
| 2 | Fine-tune LayoutLMv3/Donut, compare with baseline | Comparison table in `reports/` |
| 3 | Validation rules, duplicate and anomaly detection | Seeded-error detection rate measured |
| 4 | Review UI, database, export, API | End-to-end flow works locally |
| 5 | Evaluation report, tests, Docker, deployment, README, demo video | Live demo link |

## Resume bullet (fill in the numbers at the end)

Built **InvoiceGuard**, an AI invoice-auditing system that extracts GST invoice data from PDFs and photos using a fine-tuned LayoutLMv3 model, achieving **[X]% field-level F1** on [N] invoices (vs. [Y]% for an LLM baseline at [Z]× the cost). Added GST validation, embedding-based duplicate detection and anomaly flagging, catching **[A]%** of seeded errors; deployed with FastAPI, Streamlit and Docker.
