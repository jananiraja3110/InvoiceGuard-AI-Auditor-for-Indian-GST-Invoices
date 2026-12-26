"""A webcam picture is wide: the page is cut out and enlarged before it is read. Every other picture stays as it is."""
import sys

import pytest
from PIL import Image, ImageDraw

from invoiceguard import ocr


def _lines(x0, y0, x1, y1, n=12):
    """n text lines from the top to the bottom of a block; the first and the last one mark its corners."""
    step = (y1 - y0 - 10) / (n - 1)
    return [(x0, y0 + i * step, x1, y0 + i * step + 10) for i in range(n)]


def test_page_is_found_with_the_margins_of_a_normal_page():
    # A4 page 600 px wide at (660, 100) in a Full HD picture, text inside the usual margins
    text = _lines(660 + 0.062 * 600, 100 + 0.04 * 848.5, 660 + 0.938 * 600, 700)
    left, top, right, bottom = ocr.page_in_photo(text, 1920, 1080)
    assert abs(left - 660) <= 1 and abs(top - 100) <= 1 and abs(right - 1260) <= 1 and abs(bottom - 948.5) <= 1


def test_long_page_is_not_cut_and_the_box_stays_inside_the_picture():
    left, top, right, bottom = ocr.page_in_photo(_lines(5, 3, 400, 1075), 1920, 1080)
    assert (left, top, bottom) == (0, 0, 1080) and right > 400


def test_nothing_to_zoom():
    assert ocr.page_in_photo(_lines(700, 100, 1200, 900, n=5), 1920, 1080) is None  # hardly any text
    assert ocr.page_in_photo(_lines(300, 100, 1300, 900), 1920, 1080) is None  # the page fills the picture


def _stub(monkeypatch, quads):
    calls = []
    monkeypatch.setattr(ocr, "_engine", lambda: lambda arr, **kw: calls.append(kw) or (quads, None))
    monkeypatch.setattr(ocr, "ocr_image", lambda img: ([ocr.Word("x", (0, 0, *img.size))], 0.0))
    return calls


def test_wide_picture_is_zoomed_and_an_upright_one_is_not_touched(monkeypatch):
    quads = [[(a, b), (c, b), (c, d), (a, d)] for a, b, c, d in _lines(700, 60, 1200, 1000)]
    calls = _stub(monkeypatch, quads)
    photo = Image.new("RGB", (1920, 1080), "grey")
    ImageDraw.Draw(photo).rectangle((660, 20, 1240, 1060), fill="white")
    page = ocr._ocr_page(photo)
    assert page.photo is photo and page.image.width == ocr.PAGE_WIDTH and page.image.height > page.image.width
    assert calls == [{"use_rec": False}]  # the first look only finds the text; it does not read it

    upright = Image.new("RGB", (1240, 1754), "white")
    page = ocr._ocr_page(upright)
    assert page.image is upright and page.photo is None and len(calls) == 1


def test_wide_picture_without_text(monkeypatch):
    _stub(monkeypatch, None)
    photo = Image.new("RGB", (1920, 1080), "grey")
    assert ocr._ocr_page(photo).image is photo


def test_qr_code_is_also_searched_in_the_whole_picture(monkeypatch, tmp_path):
    """The code can lie outside the part that is cut out."""
    from invoiceguard import pipeline as pl

    seen = []
    monkeypatch.setattr(pl, "decode_qr", lambda img: seen.append(img.size) or None)
    p = pl.AuditPipeline(model_dir=tmp_path / "none", db_path=tmp_path / "q.db")
    page = ocr.Page(Image.new("RGB", (100, 141)), [], "ocr", photo=Image.new("RGB", (300, 200)))
    p.analyze_page(page, "x.jpg")
    assert seen == [(100, 141), (300, 200)]


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows setting")
def test_windows_does_not_slow_this_program_down():
    """Without this, Windows can move the app to the slow cores, and a page takes 20 to 40 seconds instead of about 4."""
    import ctypes
    from ctypes import wintypes

    ocr.full_speed.cache_clear()
    assert ocr.full_speed() is True
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = (wintypes.ULONG * 3)(1, 0, 0)
    assert kernel.GetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state))
    assert (state[1], state[2]) == (1, 0)  # we decide (1), and slowing down is off (0)


def test_other_systems_have_nothing_to_switch(monkeypatch):
    ocr.full_speed.cache_clear()
    monkeypatch.setattr(ocr.sys, "platform", "linux")
    assert ocr.full_speed() is False
    ocr.full_speed.cache_clear()
