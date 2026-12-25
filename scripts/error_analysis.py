"""Error analysis for the report (run after training; it changes nothing).

Usage: python scripts/error_analysis.py [--split test_unseen_photo]
Writes reports/error_analysis.json:
  - for each header field on the chosen split, how the wrong values relate to the truth (e.g. vendor and buyer
    GSTIN swapped, value missing, OCR misread)
  - audit stream: end-to-end false alarms and missed invalid GSTINs, broken down by layout and issue code
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import EXPECT, VALIDATION_ERROR_CODES, ModelRunner, gold_invoice, load, oracle, qr_of, same  # noqa: E402

from invoiceguard.schemas import HEADER_FIELD_NAMES  # noqa: E402
from invoiceguard.validation import validate_invoice  # noqa: E402
from invoiceguard.validation.qr import cross_check  # noqa: E402


AMOUNTS = ["taxable_value", "cgst", "sgst", "igst", "grand_total"]


def classify(field: str, pred, gold_inv) -> str:
    if pred is None:
        return "missing"
    if field == "vendor_gstin" and pred == gold_inv.buyer_gstin:
        return "took the buyer GSTIN"
    if field == "buyer_gstin" and pred == gold_inv.vendor_gstin:
        return "took the vendor GSTIN"
    if field in AMOUNTS:
        for other in AMOUNTS:
            if other != field and getattr(gold_inv, other) is not None and same(other, pred, getattr(gold_inv, other)):
                return f"took {other}"
    return "wrong value"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--model", default="models/layoutlmv3-invoice")
    ap.add_argument("--split", default="test_unseen_photo")
    args = ap.parse_args()
    data = Path(args.data)
    model = ModelRunner(Path(args.model))
    out: dict = {"split": args.split, "fields": {}}

    kinds: dict[str, Counter] = defaultdict(Counter)
    oracle_ok: dict[str, int] = Counter()
    examples: dict[str, list] = defaultdict(list)
    recs = load(data / f"{args.split}.jsonl")
    for rec in recs:
        gold = gold_invoice(rec["invoice"])
        pred, _ = model(rec)
        orc = oracle(rec)
        for f in HEADER_FIELD_NAMES:
            p, g = getattr(pred, f), getattr(gold, f)
            if same(f, p, g):
                continue
            kinds[f][classify(f, p, gold)] += 1
            oracle_ok[f] += same(f, getattr(orc, f), g)
            if len(examples[f]) < 3:
                examples[f].append({"id": rec["id"], "gold": str(g), "pred": str(p), "confidence": pred.confidence.get(f)})
    for f in HEADER_FIELD_NAMES:
        if kinds[f]:
            out["fields"][f] = {"wrong": sum(kinds[f].values()), "of": len(recs), "kinds": dict(kinds[f]),
                                "oracle_right_on_these": oracle_ok[f], "examples": examples[f]}

    # Audit stream, end to end
    audit = sorted(load(data / "audit.jsonl"), key=lambda r: r["id"])
    alarms_by_template: dict[str, Counter] = defaultdict(Counter)
    docs_by_template: Counter = Counter()
    clean_by_template: Counter = Counter()
    missed_bad_gstin = []
    for rec in audit:
        inv, _ = model(rec)
        qr = qr_of(rec)
        issues = validate_invoice(inv) + (cross_check(inv, qr) if qr else [])
        t = rec["template"]
        docs_by_template[t] += 1
        seeded = set(rec["flags"]) & set(EXPECT)
        if not seeded:
            clean_by_template[t] += 1
            codes = {f"{i.code}:{i.field}" for i in issues if i.code in VALIDATION_ERROR_CODES}
            if codes:
                alarms_by_template[t]["docs_with_false_alarm"] += 1
                for c in codes:
                    alarms_by_template[t][c] += 1
        if "bad_gstin" in seeded and not any(i.code == "INVALID_GSTIN" and i.field == "vendor_gstin" for i in issues):
            g = gold_invoice(rec["invoice"])
            missed_bad_gstin.append({"id": rec["id"], "template": t, "printed": g.vendor_gstin, "extracted": inv.vendor_gstin,
                                     "repaired_fields": inv.repaired_fields})
    out["audit_end_to_end"] = {
        "docs_by_template": dict(sorted(docs_by_template.items())),
        "docs_without_seeded_error_by_template": dict(sorted(clean_by_template.items())),
        "false_alarms_by_template": {t: dict(c) for t, c in sorted(alarms_by_template.items())},
        "missed_invalid_gstin": missed_bad_gstin,
    }
    Path("reports/error_analysis.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
