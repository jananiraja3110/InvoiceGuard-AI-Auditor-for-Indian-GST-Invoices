# Data

Everything here is generated or derived and is git-ignored. Rebuild it with:

```bash
python scripts/generate_data.py      # renders invoices + gold labels into data/synthetic/
python scripts/build_dataset.py      # runs OCR, aligns labels, writes data/processed/*.jsonl
```

| Folder | Contents |
|---|---|
| `synthetic/<split>/images` | Rendered invoices (PNG = clean, JPG = phone-photo style) |
| `synthetic/<split>/labels` | Gold JSON per invoice: every field value, every word box and label, seeded-error flags, QR payload |
| `processed/<split>.jsonl` | OCR words (RapidOCR) with labels aligned from the gold boxes; used for training and evaluation |
| `real_test/` | Empty. Put your own invoice photos here for a manual sanity check. Never commit real financial data. |

Splits: `train` (600) and `val` (100) use layouts T1–T5; `test_seen_*` (80 + 80) use T1–T5 with different
invoices; `test_unseen_*` (60 + 60) use the held-out layout T6; `audit` (240) is a date-ordered stream with
seeded wrong totals, wrong line amounts, invalid GSTINs, duplicates, recurring look-alikes and price anomalies.
