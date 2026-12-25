"""The generator's gold labels must be internally consistent, and each seeded error must be visible
to the validation rules when they read the true printed values."""

import random
from datetime import date

import pytest

from invoiceguard.synth.catalog import make_party, make_vendor
from invoiceguard.synth.generator import gold, make_invoice
from invoiceguard.synth.generator import gold_to_invoice as gold_invoice
from invoiceguard.synth.render import TEMPLATES, render
from invoiceguard.validation import validate_invoice
from invoiceguard.validation.gstin import is_valid_gstin


def _inv(seed, errors=(), template="T1"):
    rng = random.Random(seed)
    return make_invoice(rng, make_vendor(rng, template), make_party(rng), date(2026, 7, 10), errors=errors)


@pytest.mark.parametrize("seed", range(10))
def test_clean_invoice_passes_validation(seed):
    inv = gold_invoice(gold(_inv(seed)))
    assert is_valid_gstin(inv.vendor_gstin) and is_valid_gstin(inv.buyer_gstin)
    errors = [i for i in validate_invoice(inv) if i.severity.value == "error"]
    assert errors == []
    assert inv.grand_total == inv.taxable_value + (inv.cgst or 0) + (inv.sgst or 0) + (inv.igst or 0)


@pytest.mark.parametrize("error,code", [("wrong_total", "TOTAL_MISMATCH"), ("wrong_line", "LINE_MISMATCH"),
                                        ("bad_gstin", "INVALID_GSTIN")])
def test_seeded_errors_are_detectable(error, code):
    for seed in range(5):
        inv = gold_invoice(gold(_inv(seed, (error,))))
        assert code in {i.code for i in validate_invoice(inv)}


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_every_labelled_field_is_rendered(template):
    img, words = render(_inv(3, template=template))
    labels = {w["label"] for w in words}
    assert {"VENDOR_NAME", "VENDOR_GSTIN", "BUYER_GSTIN", "INVOICE_NO", "INVOICE_DATE", "TAXABLE", "TOTAL",
            "ITEM_DESC", "ITEM_AMOUNT"} <= labels
    assert all(0 <= w["box"][0] < w["box"][2] <= img.width and 0 <= w["box"][1] < w["box"][3] <= img.height for w in words)
