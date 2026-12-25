"""Evaluate InvoiceGuard end to end. Writes reports/results.json and reports/results.md.

Usage: python scripts/evaluate.py [--llm 0]

Extraction (test splits, real OCR output as input):
  oracle    labels copied from the generator through OCR alignment: the ceiling OCR allows
  rules     OCR + keyword rules (baseline; keywords written from training layouts only)
  layoutlm  fine-tuned LayoutLMv3
  llm       Claude vision extractor, only with --llm N and Anthropic credentials
Review routing: per-field confidence thresholds chosen on the validation split, applied to test splits.
  The routing design itself was chosen by 2-fold cross-validation inside the validation split (see routing_design).
Audit stream: seeded errors, duplicates and price anomalies, scored from gold values (logic only)
and from LayoutLMv3 extraction on photos (whole system).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from PIL import Image
from rapidfuzz import fuzz

from invoiceguard.detection.anomaly import IsolationForestPrice, PriceHistory, RobustPriceRule, vendor_key
from invoiceguard.detection.duplicates import InvoiceRef, TextEmbedder, cosine, find_duplicates
from invoiceguard.extraction.assemble import LabeledWord, assemble
from invoiceguard.extraction.normalize import compact, normalize_invoice_number
from invoiceguard.extraction.rules import extract_rules
from invoiceguard.review import Thresholds, choose_threshold, choose_thresholds, review_fields
from invoiceguard.schemas import HEADER_FIELD_NAMES, Invoice, LineItem, Severity
from invoiceguard.synth.generator import gold_to_invoice as gold_invoice
from invoiceguard.validation import validate_invoice
from invoiceguard.validation.qr import cross_check, decode_qr, parse_einvoice_payload, qr_confirmed

TEST_SPLITS = ["test_seen_clean", "test_seen_photo", "test_unseen_clean", "test_unseen_photo",
               "test_unseen2_clean", "test_unseen2_photo"]
SPLIT_NAMES = {"test_seen_clean": "Seen layouts, clean", "test_seen_photo": "Seen layouts, photo",
               "test_unseen_clean": "Unseen layout T6, clean", "test_unseen_photo": "Unseen layout T6, photo",
               "test_unseen2_clean": "Unseen layout T7, clean", "test_unseen2_photo": "Unseen layout T7, photo"}
AMOUNT_FIELDS = {"taxable_value", "cgst", "sgst", "igst", "grand_total"}
KEY_FIELDS = ["invoice_number", "vendor_gstin", "invoice_date", "grand_total"]
VALIDATION_ERROR_CODES = {"INVALID_GSTIN", "LINE_MISMATCH", "TAXABLE_MISMATCH", "TOTAL_MISMATCH", "GST_TYPE_CONFLICT", "QR_MISMATCH"}
Q = Decimal("0.01")


@dataclass
class Word:
    text: str
    box: tuple
    score: float = 1.0


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def same(field: str, p, g) -> bool:
    if p is None or g is None:
        return p is None and g is None
    if field == "vendor_name":  # spacing and punctuation are not substantive
        return compact(p) == compact(g)
    if field == "invoice_number":
        return normalize_invoice_number(str(p)) == normalize_invoice_number(str(g))
    if field in AMOUNT_FIELDS:
        return Decimal(str(p)).quantize(Q) == Decimal(str(g)).quantize(Q)
    return str(p) == str(g)


def item_match(p: LineItem, g: LineItem) -> bool:
    return (p.amount is not None and p.amount == g.amount and p.quantity == g.quantity and p.unit_price == g.unit_price
            and fuzz.ratio(compact(p.description), compact(g.description)) >= 85)


class ExtractionStats:
    def __init__(self):
        self.tp, self.fp, self.fn, self.correct = (defaultdict(int) for _ in range(4))
        self.docs = self.docs_all_correct = 0
        self.items_tp = self.items_pred = self.items_gold = 0
        self.seconds: list[float] = []

    def add(self, pred: Invoice, gold: Invoice, seconds: float | None = None):
        self.docs += 1
        all_ok = True
        for f in HEADER_FIELD_NAMES:
            p, g = getattr(pred, f), getattr(gold, f)
            ok = same(f, p, g)
            if ok and p is not None:
                self.tp[f] += 1
            elif not ok:
                if p is not None:
                    self.fp[f] += 1
                if g is not None:
                    self.fn[f] += 1
            self.correct[f] += ok
            all_ok &= ok
        self.docs_all_correct += all_ok
        used = set()
        for p in pred.line_items:
            for j, g in enumerate(gold.line_items):
                if j not in used and item_match(p, g):
                    used.add(j)
                    break
        self.items_tp += len(used)
        self.items_pred += len(pred.line_items)
        self.items_gold += len(gold.line_items)
        if seconds is not None:
            self.seconds.append(seconds)

    def summary(self) -> dict:
        tp, fp, fn = sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        ip = self.items_tp / self.items_pred if self.items_pred else 0.0
        ir = self.items_tp / self.items_gold if self.items_gold else 0.0
        return {
            "docs": self.docs, "field_precision": round(p, 4), "field_recall": round(r, 4),
            "field_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "exact_match": {f: round(self.correct[f] / self.docs, 4) for f in HEADER_FIELD_NAMES},
            "all_header_fields_correct": round(self.docs_all_correct / self.docs, 4),
            "line_item_precision": round(ip, 4), "line_item_recall": round(ir, 4),
            "line_item_f1": round(2 * ip * ir / (ip + ir), 4) if ip + ir else 0.0,
            "mean_seconds": round(statistics.mean(self.seconds), 4) if self.seconds else None,
        }


def words_of(rec: dict) -> list[Word]:
    return [Word(w["text"], tuple(w["box"]), w.get("score", 1.0)) for w in rec["words"]]


def oracle(rec: dict) -> Invoice:
    return assemble([LabeledWord(w["text"], tuple(w["box"]), w["label"]) for w in rec["words"]], rec["skew"])


class ModelRunner:
    def __init__(self, model_dir: Path):
        from invoiceguard.extraction.layoutlm import LayoutLMExtractor

        self.ex = LayoutLMExtractor(model_dir)

    def label(self, rec: dict) -> tuple[Invoice, float, list[LabeledWord]]:
        """Same steps as LayoutLMExtractor.extract, also returning the labelled words."""
        img = Image.open(rec["image"]).convert("RGB")
        t = time.perf_counter()
        labels, probs = self.ex.label_words(img, [w["text"] for w in rec["words"]], [w["box"] for w in rec["words"]])
        words = [LabeledWord(w["text"], tuple(w["box"]), lab, p, w.get("score", 1.0))
                 for w, lab, p in zip(rec["words"], labels, probs, strict=True)]
        inv = assemble(words, rec["skew"])
        return inv, time.perf_counter() - t, words

    def __call__(self, rec: dict) -> tuple[Invoice, float]:
        inv, secs, _ = self.label(rec)
        return inv, secs


def qr_of(rec: dict) -> dict | None:
    """Decode the e-invoice QR from the image, as the live pipeline does (None if absent or unreadable)."""
    tok = decode_qr(Image.open(rec["image"]))
    return parse_einvoice_payload(tok) if tok else None


# ---------------------------------------------------------------- review routing

def field_pairs(results) -> dict[str, list[tuple[float, bool]]]:
    """(confidence, correct) per header field, for choosing thresholds."""
    out: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for pred, gold, _ in results:
        for f in HEADER_FIELD_NAMES:
            if f in pred.confidence:
                out[f].append((pred.confidence[f], same(f, getattr(pred, f), getattr(gold, f))))
    return dict(out)


def routing_stats(results: list[tuple[Invoice, Invoice, dict | None]], thresholds: Thresholds) -> dict:
    """Score review routing exactly as the pipeline does it (validation + QR cross-check + review_fields)."""
    fields = auto = auto_ok = wrong = wrong_caught = docs_wrong = docs_wrong_flagged = docs_flagged = 0
    for pred, gold, qr in results:
        issues = validate_invoice(pred) + (cross_check(pred, qr) if qr else [])
        r = set(review_fields(pred, issues, thresholds, qr_confirmed(pred, qr)))
        doc_wrong = False
        for f in HEADER_FIELD_NAMES:
            p, g = getattr(pred, f), getattr(gold, f)
            if p is None and g is None:
                continue
            fields += 1
            ok = same(f, p, g)
            if p is not None and f not in r:
                auto += 1
                auto_ok += ok
            if not ok:
                wrong += 1
                doc_wrong = True
                wrong_caught += f in r
        flagged = bool(r) or any(i.severity == Severity.ERROR for i in issues)
        docs_flagged += flagged
        docs_wrong += doc_wrong
        docs_wrong_flagged += doc_wrong and flagged
    return {"fields": fields, "counts": {"auto": auto, "auto_ok": auto_ok, "wrong_caught": wrong_caught, "docs_flagged": docs_flagged},
            "auto_accepted_share": round(auto / fields, 4) if fields else 0,
            "auto_accepted_accuracy": round(auto_ok / auto, 4) if auto else None,
            "wrong_fields": wrong, "wrong_fields_sent_to_review": round(wrong_caught / wrong, 4) if wrong else None,
            "docs": len(results), "docs_sent_to_review": round(docs_flagged / len(results), 4),
            "docs_with_any_error": docs_wrong,
            "docs_with_error_sent_to_review": round(docs_wrong_flagged / docs_wrong, 4) if docs_wrong else None}


ROUTING_TARGET = 0.995


def fit_routing(results, variant: str) -> Thresholds:
    pairs = field_pairs(results)
    if variant.startswith("global"):
        return Thresholds(default=choose_threshold([p for v in pairs.values() for p in v], ROUTING_TARGET))
    return choose_thresholds(pairs, ROUTING_TARGET, min_count=30)


def routing_design(val_docs: list[dict]) -> dict:
    """Compare routing designs with 2-fold cross-validation inside the validation split.

    Confidence is either the label probability alone ("prob") or label probability x OCR score ("ocr"),
    taking the weakest word of the field; thresholds are one global value or one per field.
    """
    out = {}
    for variant in ["global_prob", "global_ocr", "perfield_prob", "perfield_ocr"]:
        key = variant.split("_")[1]
        docs = [(d[key], d["gold"], d["qr"]) for d in val_docs]
        halves = [docs[0::2], docs[1::2]]
        counts = None
        for k in (0, 1):
            st = routing_stats(halves[1 - k], fit_routing(halves[k], variant))
            c = {"fields": st["fields"], "auto": st["counts"]["auto"], "auto_ok": st["counts"]["auto_ok"], "docs": st["docs"],
                 "flagged": st["counts"]["docs_flagged"], "wrong": st["wrong_fields"], "caught": st["counts"]["wrong_caught"]}
            counts = c if counts is None else {n: counts[n] + c[n] for n in c}
        out[variant] = {"auto_accepted_share": round(counts["auto"] / counts["fields"], 4),
                        "auto_accepted_accuracy": round(counts["auto_ok"] / counts["auto"], 4) if counts["auto"] else None,
                        "wrong_fields": counts["wrong"],
                        "wrong_fields_sent_to_review": round(counts["caught"] / counts["wrong"], 4) if counts["wrong"] else None,
                        "docs_sent_to_review": round(counts["flagged"] / counts["docs"], 4)}
    return out


# ---------------------------------------------------------------- audit stream

EXPECT = {"wrong_total": ({"TOTAL_MISMATCH"}, None), "wrong_line": ({"LINE_MISMATCH", "TAXABLE_MISMATCH"}, None),
          "bad_gstin": ({"INVALID_GSTIN"}, "vendor_gstin")}


def audit_validation(recs, invs, qrs) -> dict:
    out = {k: {"seeded": 0, "detected": 0} for k in EXPECT}
    out["wrong_total"]["detected_by_qr"] = 0
    out["wrong_total"]["with_decoded_qr"] = 0
    no_error_docs = false_alarm_docs = 0
    alarm_codes: dict[str, int] = defaultdict(int)
    for rec, inv in zip(recs, invs, strict=True):
        qr = qrs.get(rec["id"])
        issues = validate_invoice(inv) + (cross_check(inv, qr) if qr else [])
        flags = set(rec["flags"])
        seeded = flags & set(EXPECT)
        for kind in seeded:
            codes, field = EXPECT[kind]
            out[kind]["seeded"] += 1
            out[kind]["detected"] += any(i.code in codes and (field is None or i.field == field) for i in issues) or (
                kind == "wrong_total" and any(i.code == "QR_MISMATCH" and i.field == "grand_total" for i in issues))
            if kind == "wrong_total" and qr:
                out[kind]["with_decoded_qr"] += 1
                out[kind]["detected_by_qr"] += any(i.code == "QR_MISMATCH" and i.field == "grand_total" for i in issues)
        if not seeded:
            no_error_docs += 1
            errs = [i for i in issues if i.code in VALIDATION_ERROR_CODES]
            false_alarm_docs += bool(errs)
            for i in errs:
                alarm_codes[i.code] += 1
    for k in EXPECT:
        s = out[k]
        s["recall"] = round(s["detected"] / s["seeded"], 4) if s["seeded"] else None
    out["docs_without_seeded_error"] = no_error_docs
    out["false_alarm_rate"] = round(false_alarm_docs / no_error_docs, 4) if no_error_docs else None
    out["false_alarm_codes"] = dict(alarm_codes)
    return out


def audit_duplicates(recs, invs, embeddings) -> dict:
    root = {r["id"]: r.get("duplicate_of", r["id"]) for r in recs}
    refs: list[InvoiceRef] = []
    st = {"duplicates": 0, "detected": 0, "detected_incl_possible": 0, "non_duplicates": 0, "false_positives": 0,
          "false_positives_incl_possible": 0, "recurring": 0, "recurring_false_positives": 0}
    sims = []  # (max cosine to an earlier doc, is_duplicate, is_recurring)
    for k, (rec, inv) in enumerate(zip(recs, invs, strict=True)):
        ref = InvoiceRef(rec["id"], inv.vendor_gstin, inv.vendor_name, inv.invoice_number, inv.invoice_date, inv.grand_total)
        matches = find_duplicates(ref, refs)
        strong = [m for m in matches if m.kind == "duplicate"]
        is_dup, is_rec = "duplicate_of" in rec, "recurring_of" in rec
        hit = any(root[m.other_id] == root[rec["id"]] for m in strong)
        hit_any = any(root[m.other_id] == root[rec["id"]] for m in matches)
        if is_dup:
            st["duplicates"] += 1
            st["detected"] += hit
            st["detected_incl_possible"] += hit_any
        else:
            st["non_duplicates"] += 1
            st["false_positives"] += bool(strong)
            st["false_positives_incl_possible"] += bool(matches)
            if is_rec:
                st["recurring"] += 1
                st["recurring_false_positives"] += bool(strong)
        if embeddings is not None and k:
            sims.append((max(cosine(embeddings[k], embeddings[j]) for j in range(k)), is_dup, is_rec))
        refs.append(ref)
    tp, fp = st["detected"], st["false_positives"]
    st["precision"] = round(tp / (tp + fp), 4) if tp + fp else None
    st["recall"] = round(tp / st["duplicates"], 4) if st["duplicates"] else None
    if sims:
        best = (0, 0, 0, 0, 0)
        for t in sorted({round(s, 3) for s, _, _ in sims}):
            tp_e = sum(1 for s, d, _ in sims if d and s >= t)
            fp_e = sum(1 for s, d, _ in sims if not d and s >= t)
            p = tp_e / (tp_e + fp_e) if tp_e + fp_e else 0
            r = tp_e / max(1, sum(d for _, d, _ in sims))
            f1 = 2 * p * r / (p + r) if p + r else 0
            if f1 > best[0]:
                best = (f1, t, p, r, sum(1 for s, d, rc in sims if rc and s >= t))
        st["embedding_only_best_threshold"] = {"f1": round(best[0], 4), "threshold": best[1], "precision": round(best[2], 4),
                                               "recall": round(best[3], 4), "recurring_flagged": best[4],
                                               "note": "threshold tuned on this same set, so this is optimistic"}
    return st


def audit_anomalies(recs, invs, detector_name: str) -> dict:
    hist = PriceHistory()
    det = RobustPriceRule() if detector_name == "robust_rule" else IsolationForestPrice()
    tp = fp = fn = detectable = detectable_tp = 0
    for k, (rec, inv) in enumerate(zip(recs, invs, strict=True)):
        v = vendor_key(inv.vendor_gstin, inv.vendor_name)
        if isinstance(det, IsolationForestPrice) and k % 10 == 0:
            det.fit(hist)
        flagged = det.check(hist, v, inv.line_items)
        gold = "price_anomaly" in rec["flags"]
        can = gold and any(len(hist.history(v, it)) >= 3 for it in inv.line_items)
        detectable += can
        if flagged and gold:
            tp += 1
            detectable_tp += can
        elif flagged:
            fp += 1
        elif gold:
            fn += 1
        bad = {a.line_index for a in flagged}
        hist.add(v, [it for i, it in enumerate(inv.line_items) if i not in bad])  # reviewer rejects flagged prices
    return {"seeded": tp + fn, "detected": tp, "false_positives": fp,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "detectable_seeded": detectable, "recall_on_detectable": round(detectable_tp / detectable, 4) if detectable else None}


# ---------------------------------------------------------------- report

def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def write_markdown(R: dict, path: Path) -> None:
    L = ["# InvoiceGuard evaluation results", "",
         f"Generated by `scripts/evaluate.py` on {R['generated']}. All data is synthetic (see Limitations).", "",
         "## 1. Extraction", "",
         "Input is real OCR output (RapidOCR) from rendered invoices. *Photo* splits add rotation, blur, uneven light, "
         "noise and JPEG compression. The two *unseen* layouts were never used for training and use label wording that "
         "no training layout uses: T6 (\"Document No.\", \"Assessable Value\", \"Central Tax\", ...) and T7 "
         "(\"Voucher No\", \"Consignee GST Regn. No.\", \"Bill Amount\", ...). T7 was written before the v2 model "
         "was trained, and no model results on it were seen while building v2; T6 is partly informed, because the v2 training "
         "layouts were added after seeing the v1 model fail on T6.", "",
         "| Split | Method | Field F1 | All header fields correct | Line-item F1 | Invoice no. | GSTIN | Date | Total |",
         "|---|---|---|---|---|---|---|---|---|"]
    for split in TEST_SPLITS:
        for m in ["oracle", "rules", "layoutlm", "llm"]:
            s = R["extraction"].get(split, {}).get(m)
            if not s:
                continue
            em = s["exact_match"]
            L.append(f"| {SPLIT_NAMES[split]} | {m} | {pct(s['field_f1'])} | {pct(s['all_header_fields_correct'])} | "
                     f"{pct(s['line_item_f1'])} | {pct(em['invoice_number'])} | {pct(em['vendor_gstin'])} | "
                     f"{pct(em['invoice_date'])} | {pct(em['grand_total'])} |")
    L += ["", "*oracle* = labels copied from the generator onto the OCR words: the best any extractor can do with this OCR. "
          "*rules* = keyword/regex baseline. *layoutlm* = fine-tuned LayoutLMv3. "
          + ("*llm* rows: see section 5." if R.get("llm") else "The LLM baseline was not run (see section 5)."), ""]
    t = R["timing"]
    L += ["**Speed per page:** " + f"OCR {t['ocr_single_page_median_s']:.2f}s (CPU, median of {t['ocr_pages_timed']} photo pages, "
          f"one page at a time), LayoutLMv3 {t['layoutlm_mean_s'] * 1000:.0f}ms ({t['device']}), "
          f"rules {t['rules_mean_s'] * 1000:.0f}ms.", ""]
    L += ["### Per-field exact match on the unseen layouts (photo), LayoutLMv3 vs rules", "",
          "| Field | T6 rules | T6 LayoutLMv3 | T7 rules | T7 LayoutLMv3 |", "|---|---|---|---|---|"]
    l6, l7 = R["extraction"]["test_unseen_photo"], R["extraction"]["test_unseen2_photo"]
    for f in HEADER_FIELD_NAMES:
        L.append(f"| {f} | {pct(l6['rules']['exact_match'][f])} | {pct(l6['layoutlm']['exact_match'][f])} | "
                 f"{pct(l7['rules']['exact_match'][f])} | {pct(l7['layoutlm']['exact_match'][f])} |")
    rv = R["review"]
    th = rv["thresholds"]
    L += ["", "## 2. Human review routing", "",
          "A header field goes to review if its confidence is below the threshold for that field, if it is required "
          "but missing, or if a check points at it (a failed total check flags every amount it involves). A value that "
          "matches the decoded e-invoice QR is accepted without the confidence test. Confidence is the weakest word of "
          "the field, scored as label probability × OCR recognition score. Thresholds were chosen on the validation "
          "split as the lowest value at which 99.5% of the accepted values are correct:", "",
          "| Field | Threshold |", "|---|---|"]
    L += [f"| {f} | {v:.4f} |" for f, v in th.items() if f != "default"]
    L += [f"| other fields (fewer than 30 validation values) | {th['default']:.4f} |", "",
          "| Split | Fields auto-accepted | Accuracy of auto-accepted | Wrong fields sent to review | Invoices with any error sent to review | Invoices sent to review |",
          "|---|---|---|---|---|---|"]
    for split in TEST_SPLITS:
        s = rv["splits"][split]
        L.append(f"| {SPLIT_NAMES[split]} | {pct(s['auto_accepted_share'])} | {pct(s['auto_accepted_accuracy'])} | "
                 f"{pct(s['wrong_fields_sent_to_review'])} ({s['wrong_fields']} wrong) | "
                 f"{pct(s['docs_with_error_sent_to_review'])} ({s['docs_with_any_error']} invoices) | {pct(s['docs_sent_to_review'])} |")
    L += ["", "**How the design was chosen (validation split only, 2-fold cross-validation: thresholds fitted on one half, "
          "scored on the other).** The first version used one global threshold on the label probability; it sent every "
          "invoice to review, because the model is equally sure about a word's label whether or not OCR misread a character.", "",
          "| Design | Fields auto-accepted | Accuracy of auto-accepted | Wrong fields sent to review | Invoices sent to review |",
          "|---|---|---|---|---|"]
    names = {"global_prob": "One threshold, label probability", "global_ocr": "One threshold, label prob. × OCR score",
             "perfield_prob": "Per-field thresholds, label probability", "perfield_ocr": "Per-field thresholds, label prob. × OCR score (used)"}
    for k, d in rv["routing_design_val_cv"].items():
        L.append(f"| {names[k]} | {pct(d['auto_accepted_share'])} | {pct(d['auto_accepted_accuracy'])} | "
                 f"{pct(d['wrong_fields_sent_to_review'])} ({d['wrong_fields']} wrong) | {pct(d['docs_sent_to_review'])} |")
    A = R["audit"]
    L += ["", "## 3. Audit checks on a stream of invoices", "",
          f"{A['docs']} photo-style invoices in arrival order from {A['vendors']} vendors, with seeded problems "
          f"({A['templates'].get('T6', 0)} of them use the held-out layout T6). "
          "*Gold* = checks run on the true values (tests the logic). *End-to-end* = checks run on what LayoutLMv3 extracted "
          "from the photos (tests the whole system).", "",
          "| Seeded problem | Count | Caught (gold) | Caught (end-to-end) |", "|---|---|---|---|"]
    for k, name in [("wrong_total", "Wrong grand total"), ("wrong_line", "Wrong line amount"), ("bad_gstin", "Invalid vendor GSTIN")]:
        g, e = A["validation"]["gold"][k], A["validation"]["end_to_end"][k]
        L.append(f"| {name} | {g['seeded']} | {pct(g['recall'])} | {pct(e['recall'])} |")
    g, e = A["validation"]["gold"], A["validation"]["end_to_end"]
    L.append(f"| False alarms on invoices without a seeded error | {g['docs_without_seeded_error']} | {pct(g['false_alarm_rate'])} | {pct(e['false_alarm_rate'])} |")
    q = A["qr"]
    L += ["", f"**E-invoice QR:** printed on {q['printed']} invoices, decoded from {q['decoded']} photos ({pct(q['decode_rate'])}). "
          f"Wrong totals on invoices with a decoded QR: {e['wrong_total']['with_decoded_qr']}, caught by the QR cross-check: "
          f"{e['wrong_total']['detected_by_qr']}. The QR payload is decoded but its signature is not verified.", "",
          "### Duplicates", "", "| Method | Precision | Recall | Recurring invoices wrongly flagged |", "|---|---|---|---|"]
    for src in ["gold", "end_to_end"]:
        d = A["duplicates"][src]
        L.append(f"| Key fields ({src.replace('_', '-')}) | {pct(d['precision'])} | {pct(d['recall'])} | {d['recurring_false_positives']} of {d['recurring']} |")
    emb = A["duplicates"]["end_to_end"].get("embedding_only_best_threshold")
    if emb:
        L.append(f"| Text embeddings only (MiniLM, best threshold {emb['threshold']}) | {pct(emb['precision'])} | {pct(emb['recall'])} | {emb['recurring_flagged']} of {A['duplicates']['end_to_end']['recurring']} |")
    elif A["duplicates"].get("embedding_comparison", "run") != "run":
        L.append("| Text embeddings only (MiniLM) | not run on this machine: Windows blocked a library it needs | | |")
    L += ["", "Recurring invoices (same vendor, items and amount every month, new number and date) are the hard negatives: "
          "they must not be flagged. The production detector compares vendor + invoice number + amount + date. "
          "The embedding row is only a comparison point, and its threshold was tuned on this same stream, so it is optimistic.", "",
          "### Unusual prices", "", "| Detector | Source | Precision | Recall | Recall where the item had 3+ earlier prices |", "|---|---|---|---|---|"]
    for det in ["robust_rule", "isolation_forest"]:
        for src in ["gold", "end_to_end"]:
            a = A["anomalies"][src][det]
            L.append(f"| {det.replace('_', ' ')} | {src.replace('_', '-')} | {pct(a['precision'])} | {pct(a['recall'])} | "
                     f"{pct(a['recall_on_detectable'])} ({a['detectable_seeded']} of {a['seeded']}) |")
    tr = R["training"]
    layouts = "fixed layouts T1–T5 plus the randomly varied layout TR" if "train_extra" in tr.get("train_splits", []) \
        else "fixed layouts T1–T5"
    L += ["", "## 4. Training", "", f"LayoutLMv3-base fine-tuned on {tr.get('train_docs', '?')} invoices "
          f"({layouts}, half photo-style), best validation entity F1 {tr.get('best_val_entity_f1', '?')} "
          f"(validation = {tr.get('val_docs', '?')} invoices of layouts T1–T5). See `{tr.get('log', 'reports/training_log.json')}`.",
          "", "## 5. LLM baseline", ""]
    if R.get("llm"):
        for split, s in R["llm"].items():
            L.append(f"- {SPLIT_NAMES[split]}: field F1 {pct(s['field_f1'])} on {s['docs']} invoices, "
                     f"mean {s['mean_seconds']:.1f}s and ${s['mean_cost_usd']:.4f} per invoice ({s['model']}).")
    else:
        L.append("Not run: no Anthropic credentials on this machine. The extractor is implemented in "
                 "`src/invoiceguard/extraction/llm.py`; run `python scripts/evaluate.py --llm 50` after `ant auth login` "
                 "(or setting `ANTHROPIC_API_KEY`). No numbers are reported or estimated for it.")
    L += ["", "## Limitations", "",
          "- Every number above comes from synthetic invoices made by this project's generator. Real invoices have more "
          "layouts, handwriting, stamps, folds and multi-page documents, so expect lower accuracy on real data. "
          "`data/real_test/` is empty: no real invoice photos were available.",
          "- The unseen-layout splits are two held-out templates. They show generalisation to new wording and arrangement, "
          "but not to the full variety of real invoices.",
          "- Seeded errors are simple (one wrong number, one wrong GSTIN character). Real fraud and mistakes can be subtler.",
          "- The QR signature is not verified; the synthetic QR uses a shortened, random signature.",
          "- LayoutLMv3 weights are licensed CC BY-NC-SA 4.0: fine for a portfolio or research, not for commercial use."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--model", default="models/layoutlmv3-invoice")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--training-log", default="reports/training_log.json")
    ap.add_argument("--llm", type=int, default=0, help="run the Claude extractor on the first N invoices of each photo split")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(exist_ok=True)
    import torch

    model = ModelRunner(Path(args.model))
    R: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "extraction": {}, "review": {"splits": {}}}

    # Validation split: choose the routing design and the review thresholds.
    # (Field-level validation scores are kept too: any tuning decision is made on these, never on test.)
    val_docs = []
    val_stats = {m: ExtractionStats() for m in ["oracle", "rules", "layoutlm"]}
    for rec in load(data / "val.jsonl"):
        pred, secs, words = model.label(rec)
        gold = gold_invoice(rec["invoice"])
        val_stats["oracle"].add(oracle(rec), gold)
        val_stats["rules"].add(extract_rules(words_of(rec), rec["skew"]), gold)
        val_stats["layoutlm"].add(pred, gold, secs)
        prob_only = assemble([dataclasses.replace(w, ocr_score=1.0) for w in words], rec["skew"])
        val_docs.append({"ocr": pred, "prob": prob_only, "gold": gold, "qr": qr_of(rec)})
    R["val_extraction"] = {m: s.summary() for m, s in val_stats.items()}
    print("val", {m: R["val_extraction"][m]["field_f1"] for m in val_stats}, flush=True)
    R["review"]["routing_design_val_cv"] = routing_design(val_docs)
    print("routing design (val 2-fold CV)", json.dumps(R["review"]["routing_design_val_cv"]), flush=True)
    val_results = [(d["ocr"], d["gold"], d["qr"]) for d in val_docs]
    thresholds = fit_routing(val_results, "perfield_ocr")  # the design used by the product (see docs/REVIEW.md)
    R["review"]["design"] = "per-field thresholds on min(label probability x OCR score) over the field's words"
    R["review"]["thresholds"] = {"default": round(thresholds.default, 4), **{f: round(v, 4) for f, v in thresholds.per_field.items()}}
    R["review"]["val_in_sample"] = routing_stats(val_results, thresholds)
    Path(args.model, "review_threshold.json").write_text(thresholds.to_json(
        target_accuracy=ROUTING_TARGET, chosen_on="val split",
        confidence="min over the field's words of label probability x OCR score"))
    print("review thresholds", R["review"]["thresholds"], flush=True)

    ocr_secs, rules_secs = [], []
    for split in TEST_SPLITS:
        recs = load(data / f"{split}.jsonl")
        stats = {m: ExtractionStats() for m in ["oracle", "rules", "layoutlm"]}
        routed = []
        for rec in recs:
            gold = gold_invoice(rec["invoice"])
            ocr_secs.append(rec["ocr_seconds"])
            stats["oracle"].add(oracle(rec), gold)
            t = time.perf_counter()
            r_inv = extract_rules(words_of(rec), rec["skew"])
            rules_secs.append(time.perf_counter() - t)
            stats["rules"].add(r_inv, gold, rules_secs[-1])
            pred, secs = model(rec)
            stats["layoutlm"].add(pred, gold, secs)
            routed.append((pred, gold, qr_of(rec)))
        R["extraction"][split] = {m: s.summary() for m, s in stats.items()}
        R["review"]["splits"][split] = routing_stats(routed, thresholds)
        print(split, {m: R["extraction"][split][m]["field_f1"] for m in stats}, flush=True)

    # OCR latency as the API sees it: one page at a time, one process, all CPU threads.
    # (rec["ocr_seconds"] was measured during the dataset build with several OCR processes sharing the CPU.)
    from invoiceguard.ocr import ocr_image

    photo = load(data / "test_seen_photo.jsonl")[:11]
    ocr_image(Image.open(photo[0]["image"]).convert("RGB"))  # warm-up: loads the ONNX models
    ocr_lat = []
    for rec in photo[1:]:
        img = Image.open(rec["image"]).convert("RGB")
        t = time.perf_counter()
        ocr_image(img)
        ocr_lat.append(time.perf_counter() - t)
    lm_secs = [R["extraction"][s]["layoutlm"]["mean_seconds"] for s in TEST_SPLITS]
    R["timing"] = {"ocr_single_page_median_s": round(statistics.median(ocr_lat), 3), "ocr_pages_timed": len(ocr_lat),
                   "ocr_dataset_build_mean_s": round(statistics.mean(ocr_secs), 3),
                   "rules_mean_s": statistics.mean(rules_secs), "layoutlm_mean_s": statistics.mean(lm_secs),
                   "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}

    # Audit stream
    recs = sorted(load(data / "audit.jsonl"), key=lambda r: r["id"])
    gold_invs = [gold_invoice(r["invoice"]) for r in recs]
    e2e_invs = [model(r)[0] for r in recs]
    qrs, printed = {}, 0
    for r in recs:
        if r["qr"]:
            printed += 1
            tok = decode_qr(Image.open(r["image"]))
            payload = parse_einvoice_payload(tok) if tok else None
            if payload:
                qrs[r["id"]] = payload
    try:  # comparison only; the product's duplicate check does not use embeddings
        emb = TextEmbedder().embed([" ".join(w["text"] for w in r["words"]) for r in recs])
        emb_note = None
    except (ImportError, OSError) as e:  # e.g. Windows Smart App Control blocking a pyarrow DLL
        emb, emb_note = None, f"skipped: {type(e).__name__}: {str(e)[:160]}"
        print("embedding comparison", emb_note, flush=True)
    R["audit"] = {
        "docs": len(recs), "vendors": len({g.vendor_name for g in gold_invs}),
        "templates": dict(sorted(Counter(r["template"] for r in recs).items())),
        "qr": {"printed": printed, "decoded": len(qrs), "decode_rate": round(len(qrs) / printed, 4) if printed else None},
        "validation": {"gold": audit_validation(recs, gold_invs, {}), "end_to_end": audit_validation(recs, e2e_invs, qrs)},
        "duplicates": {"gold": audit_duplicates(recs, gold_invs, None), "end_to_end": audit_duplicates(recs, e2e_invs, emb),
                       "embedding_comparison": emb_note or "run"},
        "anomalies": {src: {d: audit_anomalies(recs, invs, d) for d in ["robust_rule", "isolation_forest"]}
                      for src, invs in [("gold", gold_invs), ("end_to_end", e2e_invs)]},
    }

    log = Path(args.training_log)
    if log.exists():
        tl = json.loads(log.read_text())
        splits = tl["args"].get("train_splits", ["train"])
        R["training"] = {"best_val_entity_f1": round(tl["best_val_entity_f1"], 4), "epochs": len(tl["epochs"]),
                         "train_splits": splits, "log": log.as_posix(),
                         "train_docs": sum(sum(1 for _ in open(data / f"{s}.jsonl", encoding="utf-8")) for s in splits),
                         "val_docs": sum(1 for _ in open(data / "val.jsonl", encoding="utf-8"))}
    else:
        R["training"] = {}

    if args.llm:
        from invoiceguard.extraction.llm import LLMExtractor

        llm = LLMExtractor()
        R["llm"] = {}
        for split in ["test_seen_photo", "test_unseen_photo", "test_unseen2_photo"]:
            st, costs, model_name = ExtractionStats(), [], ""
            for rec in load(data / f"{split}.jsonl")[: args.llm]:
                res = llm.extract(Image.open(rec["image"]))
                st.add(res.invoice, gold_invoice(rec["invoice"]), res.seconds)
                costs.append(res.cost_usd)
                model_name = res.model
            s = st.summary()
            R["llm"][split] = {**s, "mean_cost_usd": statistics.mean(costs), "model": model_name}
            R["extraction"][split]["llm"] = s

    (out / "results.json").write_text(json.dumps(R, indent=2, default=str), encoding="utf-8")
    write_markdown(R, out / "results.md")
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
