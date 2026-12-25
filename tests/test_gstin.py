import pytest

from invoiceguard.validation.gstin import gstin_checksum, is_valid_gstin

# Built from a made-up PAN so the tests do not depend on a real business.
BASE = "27ABCDE1234F1Z"
VALID = BASE + gstin_checksum(BASE)


def test_valid_gstin():
    assert is_valid_gstin(VALID)
    assert is_valid_gstin(VALID.lower())


def test_bad_checksum():
    wrong = "0" if VALID[-1] != "0" else "1"
    assert not is_valid_gstin(VALID[:-1] + wrong)


@pytest.mark.parametrize("gstin", [None, "", "27ABCDE1234F1Z", "27ABCDE1234F1X5", "00ABCDE1234F1Z5", "AB27CDE1234F1Z5"])
def test_invalid_format(gstin):
    assert not is_valid_gstin(gstin)
