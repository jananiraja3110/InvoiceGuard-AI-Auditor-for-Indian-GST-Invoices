"""Turn a PDF or image into page images plus OCR words with bounding boxes.

PDFs with a text layer use PyMuPDF words directly (exact, fast). Scanned PDFs and images use
RapidOCR (ONNX runtime, pip-installable, no system binary needed).
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


@dataclass
class Word:
    text: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in page pixels
    score: float = 1.0


@dataclass
class Page:
    image: Image.Image
    words: list[Word]
    source: str  # "pdf_text" or "ocr"
    skew: float = 0.0  # radians, estimated text-line angle
    photo: Image.Image | None = None  # the whole picture, if `image` is only the part of it that shows the page


# OCR often drops spaces: "GSTIN:08ABC..." "FoodsPvtLtd" "BillNo.GST/0163". Split at these boundaries.
_SPLIT_RE = re.compile(r"(?<=:)(?=[A-Za-z0-9])|(?<=[a-z])(?=[A-Z])|(?<=[a-z]\.)(?=[A-Z])")


def refine_words(words: list[Word]) -> list[Word]:
    out = []
    for w in words:
        parts = [p for p in _SPLIT_RE.split(w.text) if p]
        if len(parts) == 1:
            out.append(w)
            continue
        x0, y0, x1, y1 = w.box
        n, pos = len(w.text), 0
        for p in parts:
            a = x0 + (x1 - x0) * pos / n
            pos += len(p)
            out.append(Word(p, (a, y0, x0 + (x1 - x0) * pos / n, y1), w.score))
    return out


def estimate_skew(quads) -> float:
    angles = []
    for q in quads:
        (xa, ya), (xb, yb) = q[0], q[1]
        if xb - xa > 80:
            angles.append(np.arctan2(yb - ya, xb - xa))
    return float(np.median(angles)) if angles else 0.0


@lru_cache(maxsize=1)
def full_speed() -> bool:
    """Ask Windows to run this program (and only this one) at normal speed. Windows can move a program without a window
    to the slow cores of newer Intel processors. There the OCR threads wait for each other: on the development laptop
    one page took 22 to 45 seconds instead of 2 to 5. Returns False where there is nothing to switch."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        # PROCESS_POWER_THROTTLING_STATE: version 1, we control "execution speed", throttling off
        state = (wintypes.ULONG * 3)(1, 1, 0)
        process_power_throttling = 4
        return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), process_power_throttling, state, ctypes.sizeof(state)))
    except (OSError, AttributeError):  # Windows before version 10 (1709)
        return False


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    full_speed()
    # OCR_THREADS caps ONNX Runtime threads; set it when running several OCR processes in parallel,
    # otherwise each process starts one thread per core and they fight over the CPU.
    threads = int(os.getenv("OCR_THREADS", "-1"))
    # The angle classifier only fixes upside-down text lines; skipping it saves time on normal pages.
    kwargs = {"use_cls": os.getenv("OCR_USE_CLS", "0") == "1"}
    if threads > 0:
        kwargs["intra_op_num_threads"] = threads
    return RapidOCR(**kwargs)


def _split_line(text: str, quad, score: float) -> list[Word]:
    """RapidOCR returns text lines; split each into words with boxes proportional to character position."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    n = max(len(text), 1)
    out = []
    for m in re.finditer(r"\S+", text):
        a = x0 + (x1 - x0) * m.start() / n
        b = x0 + (x1 - x0) * m.end() / n
        out.append(Word(m.group(), (a, y0, b, y1), float(score)))
    return out


def ocr_image(img: Image.Image) -> tuple[list[Word], float]:
    arr = np.array(img.convert("RGB"))[:, :, ::-1]  # RGB -> BGR
    result, _ = _engine()(arr)
    words: list[Word] = []
    for quad, text, score in result or []:
        words.extend(_split_line(text, quad, score))
    return refine_words(words), estimate_skew([r[0] for r in result or []])


def load_document(path: str | Path, dpi: int = 150, max_pages: int | None = None) -> list[Page]:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF

        pages = []
        with fitz.open(path) as doc:
            for i, p in enumerate(doc):
                if max_pages is not None and i >= max_pages:
                    break
                scale = dpi / 72
                pix = p.get_pixmap(matrix=fitz.Matrix(scale, scale))
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                words = [Word(w[4], (w[0] * scale, w[1] * scale, w[2] * scale, w[3] * scale))
                         for w in p.get_text("words")]
                if len(words) >= 10:
                    pages.append(Page(img, words, "pdf_text"))
                else:
                    pages.append(_ocr_page(img))
        return pages
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return [_ocr_page(img)]


# The pages the model learned from: A4 at 150 dpi, with these margins around the text (medians of the training pages).
PAGE_WIDTH, PAGE_RATIO, SIDE_MARGIN, TOP_MARGIN = 1240, 2 ** 0.5, 0.062, 0.04


def page_in_photo(boxes: list[tuple[float, float, float, float]], width: int, height: int) -> tuple[int, int, int, int] | None:
    """Where the page lies in a picture with a desk around it, judged by where the text is (x0, y0, x1, y1).
    None if there is little text or if it already covers half of the width."""
    if len(boxes) < 10:
        return None
    x0, y0, x1, y1 = (f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max)))
    if x1 - x0 >= width / 2:
        return None
    page_w = (x1 - x0) / (1 - 2 * SIDE_MARGIN)
    page_h = page_w * PAGE_RATIO
    left, top = x0 - SIDE_MARGIN * page_w, y0 - TOP_MARGIN * page_h
    bottom = max(top + page_h, y1 + TOP_MARGIN * page_h)
    return max(0, round(left)), max(0, round(top)), min(width, round(left + page_w)), min(height, round(bottom))


def zoom_to_page(img: Image.Image) -> Image.Image | None:
    """A webcam picture is wide, so an upright page fills only its middle: small text, and every column in another place
    than the model learned. Cut the page out and enlarge it. None if the picture is upright or the page fills it."""
    if img.width <= img.height:
        return None
    quads, _ = _engine()(np.array(img.convert("RGB"))[:, :, ::-1], use_rec=False)  # only find the text, do not read it yet
    corners = [([p[0] for p in q], [p[1] for p in q]) for q in quads or []]
    box = page_in_photo([(min(xs), min(ys), max(xs), max(ys)) for xs, ys in corners], *img.size)
    if box is None:
        return None
    page = img.crop(box)
    scale = min(3.0, PAGE_WIDTH / page.width)
    return page.resize((round(page.width * scale), round(page.height * scale)), Image.LANCZOS) if scale > 1 else page


def _ocr_page(img: Image.Image) -> Page:
    page, photo = zoom_to_page(img), img
    if page is None:
        page, photo = img, None
    words, skew = ocr_image(page)
    return Page(page, words, "ocr", skew, photo)
