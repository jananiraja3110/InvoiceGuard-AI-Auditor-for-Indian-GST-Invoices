"""Give each OCR word the label of the rendered (gold) words it covers. Used to build training data
from real OCR output, so the model learns from the same noisy tokens it sees at inference time."""

from __future__ import annotations

from collections import defaultdict


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def align_labels(ocr_boxes: list, gold_words: list[dict], min_overlap: float = 0.25) -> list[str]:
    """Overlap is summed per label, so an OCR token that merges several gold words of one field
    (e.g. '29May2026' covering '29', 'May', '2026') still gets that field's label."""
    labels = []
    for box in ocr_boxes:
        area = _area(box) or 1.0
        per_label: dict[str, float] = defaultdict(float)
        for g in gold_words:
            i = _inter(box, g["box"])
            if i > 0:
                per_label[g["label"]] += i
        if not per_label:
            labels.append("O")
            continue
        label, inter = max(per_label.items(), key=lambda kv: kv[1])
        labels.append(label if inter / area >= min_overlap else "O")
    return labels
