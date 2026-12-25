"""Turn a PDF or image into page images plus OCR words with bounding boxes.

PDFs with a text layer use PyMuPDF words directly (exact, fast). Scanned PDFs and images use
RapidOCR (ONNX runtime, pip-installable, no system binary needed).
"""

from __future__ import annotations

import os
import re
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
def _engine():
    from rapidocr_onnxruntime import RapidOCR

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


def _ocr_page(img: Image.Image) -> Page:
    words, skew = ocr_image(img)
    return Page(img, words, "ocr", skew)
