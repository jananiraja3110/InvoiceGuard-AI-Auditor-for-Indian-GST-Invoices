"""Fine-tuned LayoutLMv3 extractor: labels every OCR word using text + position + page image."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from invoiceguard.extraction.assemble import LabeledWord, assemble
from invoiceguard.extraction.labels import LABELS
from invoiceguard.schemas import Invoice

BASE_MODEL = "microsoft/layoutlmv3-base"
MAX_LEN = 512


def normalize_box(box, width: int, height: int) -> list[int]:
    x0, y0, x1, y1 = box
    clamp = lambda v: max(0, min(1000, int(v)))  # noqa: E731
    return [clamp(1000 * x0 / width), clamp(1000 * y0 / height), clamp(1000 * x1 / width), clamp(1000 * y1 / height)]


def get_processor(name_or_dir: str = BASE_MODEL):
    from transformers import LayoutLMv3Processor
    # apply_ocr=False: we supply our own OCR words (the default would call Tesseract)
    return LayoutLMv3Processor.from_pretrained(name_or_dir, apply_ocr=False)


def encode(processor, image: Image.Image, texts: list[str], boxes: list[list[int]], labels: list[int] | None = None):
    return processor(image, text=texts, boxes=boxes, word_labels=labels, truncation=True, padding="max_length",
                     max_length=MAX_LEN, return_tensors="pt")


class LayoutLMExtractor:
    def __init__(self, model_dir: str | Path = "models/layoutlmv3-invoice", device: str | None = None):
        from transformers import LayoutLMv3ForTokenClassification

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = get_processor(str(model_dir))
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(str(model_dir)).to(self.device).eval()

    @torch.no_grad()
    def label_words(self, image: Image.Image, texts: list[str], boxes_px: list) -> tuple[list[str], list[float]]:
        if not texts:
            return [], []
        boxes = [normalize_box(b, image.width, image.height) for b in boxes_px]
        enc = encode(self.processor, image, texts, boxes)
        word_ids = enc.word_ids(0)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.autocast(self.device, enabled=self.device == "cuda", dtype=torch.float16):
            logits = self.model(**enc).logits[0].float()
        probs = logits.softmax(-1).cpu()
        labels, confs = ["O"] * len(texts), [0.0] * len(texts)
        seen = set()
        for tok, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            p, k = probs[tok].max(-1)
            labels[wid], confs[wid] = LABELS[int(k)], float(p)
        return labels, confs

    def extract(self, image: Image.Image, words, skew: float = 0.0) -> Invoice:
        texts = [w.text for w in words]
        boxes = [w.box for w in words]
        labels, confs = self.label_words(image, texts, boxes)
        return assemble([LabeledWord(w.text, tuple(w.box), lab, c, getattr(w, "score", 1.0))
                         for w, lab, c in zip(words, labels, confs, strict=True)], skew)
