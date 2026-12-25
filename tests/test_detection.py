from datetime import date
from decimal import Decimal as D

from invoiceguard.detection.anomaly import IsolationForestPrice, PriceHistory, RobustPriceRule
from invoiceguard.detection.duplicates import InvoiceRef, find_duplicates, number_match
from invoiceguard.schemas import LineItem

G = "27ABCDE1234F1Z5"


def ref(i, number, total, day, gstin=G):
    return InvoiceRef(str(i), gstin, "Shree Traders", number, date(2026, 7, day), D(total))


def test_exact_rescan_is_a_duplicate():
    m = find_duplicates(ref(2, "INV/26-27/0042", "1000.00", 10), [ref(1, "INV/26-27/0042", "1000.00", 10)])
    assert m and m[0].kind == "duplicate" and m[0].other_id == "1"


def test_number_match_needs_same_digits_but_tolerates_letter_slips():
    assert number_match("INV/26-27/0042", "lNV/26-27/0042") > 0.9  # letter misread: still the same invoice
    assert number_match("INV/26-27/0042", "INV/26-27/0043") == 0.0  # the next invoice in the series
    assert number_match("TI/26-27/757", "T1/26-27/757") == 0.0  # an OCR slip that adds a digit is not forgiven


def test_recurring_invoice_is_not_a_duplicate():
    """Same vendor, same amount every month, but a new number and date."""
    m = find_duplicates(ref(2, "INV/26-27/0043", "1000.00", 10 + 0), [ref(1, "INV/26-27/0042", "1000.00", 9)])
    assert m == []


def test_same_amount_and_day_without_number_is_possible_duplicate():
    m = find_duplicates(ref(2, None, "1000.00", 10), [ref(1, "INV/26-27/0042", "1000.00", 10)])
    assert m and m[0].kind == "possible_duplicate"


def test_other_vendor_never_matches():
    other = "29PQRSX9876K2Z1"
    assert find_duplicates(ref(2, "INV/1", "10.00", 1, gstin=other), [ref(1, "INV/1", "10.00", 1)]) == []


def items(price, desc="Basmati Rice 25kg", qty=2):
    return [LineItem(description=desc, hsn_sac="1006", quantity=D(qty), unit_price=D(price), amount=D(price) * qty)]


def build_history(prices):
    h = PriceHistory()
    for p in prices:
        h.add("V1", items(p))
    return h


def test_robust_rule_flags_a_price_jump_but_not_normal_drift():
    h = build_history(["1850", "1870", "1830", "1890", "1860"])
    rule = RobustPriceRule()
    assert rule.check(h, "V1", items("1900")) == []
    flagged = rule.check(h, "V1", items("4200"))
    assert len(flagged) == 1 and flagged[0].ratio > 2


def test_rule_needs_history_and_fuzzy_matches_item_names():
    rule = RobustPriceRule()
    assert rule.check(build_history(["1850", "1860"]), "V1", items("5000")) == []  # only 2 earlier prices
    h = build_history(["1850", "1870", "1830", "1890"])
    assert rule.check(h, "V1", items("5000", desc="Basmati Rice 25 kg")), "OCR spacing must not split the history"


def test_isolation_forest_flags_outlier():
    import random

    rng = random.Random(0)
    h = PriceHistory()
    for _ in range(15):
        for d, p in [("Rice", 1850), ("Sugar", 2100), ("Tea", 380)]:
            h.add("V1", items(f"{p * rng.uniform(0.97, 1.03):.2f}", desc=d))
    det = IsolationForestPrice(contamination=0.05)
    det.fit(h)
    assert det.check(h, "V1", items("6000", desc="Rice"))
    assert not det.check(h, "V1", items("1860", desc="Rice"))
