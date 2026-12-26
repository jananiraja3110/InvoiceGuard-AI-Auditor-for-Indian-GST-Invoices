"""End-to-end audit of one uploaded invoice: OCR -> extraction -> validation -> QR cross-check ->
duplicate and price-anomaly checks -> review routing -> storage."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from invoiceguard.detection.anomaly import PriceAnomaly, RobustPriceRule, vendor_key
from invoiceguard.detection.duplicates import DuplicateMatch, InvoiceRef, find_duplicates
from invoiceguard.extraction.rules import extract_rules
from invoiceguard.multipage import merge_pages
from invoiceguard.ocr import Page, full_speed, load_document
from invoiceguard.review import Thresholds, review_fields
from invoiceguard.schemas import Invoice, Issue, Severity
from invoiceguard.storage import Store
from invoiceguard.validation import validate_invoice
from invoiceguard.validation.qr import cross_check, decode_qr, parse_einvoice_payload, qr_confirmed

DEFAULT_MODEL_DIR = Path("models/layoutlmv3-invoice")
MAX_PAGES = 10  # OCR is ~4 s a page; longer files are almost never a single invoice


@dataclass
class AuditResult:
    file_name: str
    invoice: Invoice
    issues: list[Issue]
    duplicates: list[DuplicateMatch]
    price_anomalies: list[PriceAnomaly]
    review_fields: list[str]
    qr_status: str  # "absent", "decoded", "unreadable"
    qr: dict | None
    extractor: str
    timings: dict[str, float]
    page_count: int = 1
    ran: list[str] = field(default_factory=list)  # optional checks that could run: "prices", "buyer", "pages"
    checked_by_person: bool | None = False  # True once a person has saved the values; None: saved by an older version
    invoice_id: int | None = None
    ocr_text: str = field(default="", repr=False)

    @property
    def needs_review(self) -> bool:
        return bool(self.review_fields or self.duplicates or self.price_anomalies
                    or any(i.severity == Severity.ERROR for i in self.issues))

    def summary(self) -> dict:
        """JSON-friendly result (without the invoice itself)."""
        return {"issues": [i.model_dump(mode="json") for i in self.issues],
                "duplicates": [asdict(d) for d in self.duplicates],
                "price_anomalies": [{**asdict(a), "unit_price": str(a.unit_price)} for a in self.price_anomalies],
                "review_fields": self.review_fields, "qr_status": self.qr_status, "qr": self.qr,
                "extractor": self.extractor, "timings": self.timings, "page_count": self.page_count,
                "ran": self.ran, "checked_by_person": self.checked_by_person, "needs_review": self.needs_review}

    def to_dict(self) -> dict:
        return {"invoice_id": self.invoice_id, "file_name": self.file_name,
                "invoice": self.invoice.model_dump(mode="json"), **self.summary()}


class AuditPipeline:
    # Checking for duplicates and then storing must not interleave between two concurrent uploads. Shared by all
    # pipelines of the process: the app keeps one with the AI model and one without it on the same database.
    _lock = threading.Lock()

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, db_path: str | Path = "invoiceguard.db",
                 review_threshold: float | None = None, use_model: bool = True):
        full_speed()
        model_dir = Path(model_dir)
        self.extractor = None
        if use_model and (model_dir / "config.json").exists():
            from invoiceguard.extraction.layoutlm import LayoutLMExtractor
            self.extractor = LayoutLMExtractor(model_dir)
        # Per-field thresholds chosen on validation data by scripts/evaluate.py; a number overrides them all.
        self.thresholds = (Thresholds.load(model_dir / "review_threshold.json") if review_threshold is None
                           else Thresholds(default=review_threshold))
        self.store = Store(db_path)
        self.price_rule = RobustPriceRule()

    @property
    def extractor_name(self) -> str:
        return "layoutlmv3" if self.extractor else "rules"

    def extract(self, page: Page) -> Invoice:
        if self.extractor:
            return self.extractor.extract(page.image, page.words, page.skew)
        return extract_rules(page.words, page.skew)

    def check(self, inv: Invoice, *, qr: dict | None, ocr_text: str, exclude_id: int | None = None) -> tuple:
        """All checks on one invoice: (issues, duplicates, price anomalies, names of the optional checks that ran)."""
        issues, ran = validate_invoice(inv), []
        if qr:
            issues += cross_check(inv, qr)
        ours = self.store.get_setting("company_gstin").strip().upper()
        if ours and inv.buyer_gstin:
            ran.append("buyer")
        if ours and inv.buyer_gstin and inv.buyer_gstin.strip().upper() != ours:
            issues.append(Issue(code="NOT_ADDRESSED_TO_US", severity=Severity.WARNING, field="buyer_gstin",
                                message=f"Buyer GSTIN {inv.buyer_gstin} is not your company GSTIN {ours}: "
                                        "input tax credit cannot be claimed on someone else's invoice"))
        ref = InvoiceRef(str(exclude_id or "new"), inv.vendor_gstin, inv.vendor_name, inv.invoice_number,
                         inv.invoice_date, inv.grand_total, ocr_text)
        # A duplicate is the later copy: when re-checking a stored invoice, compare it only with earlier uploads,
        # so the original does not get flagged once its copy arrives.
        earlier = [r for r in self.store.refs() if exclude_id is None or int(r.id) < exclude_id]
        dups = find_duplicates(ref, earlier)
        for d in dups:
            sev = Severity.ERROR if d.kind == "duplicate" else Severity.WARNING
            issues.append(Issue(code="DUPLICATE" if d.kind == "duplicate" else "POSSIBLE_DUPLICATE", severity=sev,
                                field="invoice_number", message=f"Matches stored invoice #{d.other_id} ({', '.join(d.reasons)})"))
        history, vendor = self.store.price_history(), vendor_key(inv.vendor_gstin, inv.vendor_name)
        if self.price_rule.can_check(history, vendor, inv.line_items):
            ran.append("prices")
        anomalies = self.price_rule.check(history, vendor, inv.line_items)
        for a in anomalies:
            issues.append(Issue(code="PRICE_ANOMALY", severity=Severity.WARNING, field=f"line_items[{a.line_index}]",
                                message=f"{a.description}: {a.reason}"))
        return issues, dups, anomalies, ran

    def review_fields(self, inv: Invoice, issues: list[Issue], qr: dict | None = None) -> list[str]:
        return review_fields(inv, issues, self.thresholds, qr_confirmed(inv, qr))

    def analyze_pages(self, pages: list[Page], file_name: str, ocr_seconds: float = 0.0) -> AuditResult:
        """Extract every page, merge them into one invoice, then run all checks once."""
        t = time.perf_counter()
        merged, page_issues = merge_pages([self.extract(p) for p in pages])
        t_extract = time.perf_counter() - t
        views = (view for p in pages for view in (p.image, p.photo) if view is not None)
        token = next((tok for tok in map(decode_qr, views) if tok), None)
        qr = parse_einvoice_payload(token) if token else None
        qr_status = "decoded" if qr else ("unreadable" if token else "absent")
        ocr_text = " ".join(w.text for p in pages for w in p.words)
        issues, dups, anomalies, ran = self.check(merged, qr=qr, ocr_text=ocr_text)
        issues += page_issues
        if len(pages) > 1:
            ran.append("pages")
        return AuditResult(file_name=file_name, invoice=merged, issues=issues, duplicates=dups, price_anomalies=anomalies,
                           review_fields=self.review_fields(merged, issues, qr), qr_status=qr_status, qr=qr,
                           extractor=self.extractor_name, page_count=len(pages), ran=ran, ocr_text=ocr_text,
                           timings={"ocr_s": round(ocr_seconds, 3), "extract_s": round(t_extract, 3),
                                    "total_s": round(ocr_seconds + time.perf_counter() - t, 3)})

    def analyze_page(self, page: Page, file_name: str, ocr_seconds: float = 0.0) -> AuditResult:
        return self.analyze_pages([page], file_name, ocr_seconds)

    def process_file(self, path: str | Path, file_name: str | None = None, save: bool = True) -> AuditResult:
        t = time.perf_counter()
        pages = load_document(path, max_pages=MAX_PAGES)
        ocr_s = time.perf_counter() - t
        with self._lock:
            result = self.analyze_pages(pages, file_name or Path(path).name, ocr_s)
            if save:
                result.invoice_id = self.store.add(result.file_name, result.invoice, result.summary(), result.ocr_text)
                self.store.save_document(result.invoice_id, result.file_name, Path(path).read_bytes())
        return result

    def save_corrections(self, invoice_id: int, inv: Invoice, status: str | None = None, confirmed: bool = True) -> dict:
        """Re-run all checks on reviewer-corrected data and store it. With confirmed=False only the check results are
        new: nobody has vouched for the values yet, so they keep their AI scores."""
        row = self.store.get(invoice_id)
        if row is None:
            raise KeyError(invoice_id)
        old = row["result"]
        if confirmed:
            inv.confidence = {k: 1.0 for k in inv.confidence}  # a human has checked these values
        with self._lock:
            issues, dups, anomalies, ran = self.check(inv, qr=old.get("qr"), ocr_text=row["ocr_text"], exclude_id=invoice_id)
            result = AuditResult(file_name=row["file_name"], invoice=inv, issues=issues, duplicates=dups,
                                 price_anomalies=anomalies, review_fields=self.review_fields(inv, issues, old.get("qr")),
                                 qr_status=old.get("qr_status", "absent"), qr=old.get("qr"), extractor=old.get("extractor", ""),
                                 timings=old.get("timings", {}), page_count=old.get("page_count", 1), ran=ran,
                                 checked_by_person=True if confirmed else old.get("checked_by_person"), invoice_id=invoice_id)
            self.store.update(invoice_id, inv, result.summary(), status)
        return result.to_dict()
