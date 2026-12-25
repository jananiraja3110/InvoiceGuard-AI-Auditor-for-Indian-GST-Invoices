"""Make a clean rendered invoice look like a phone photo, moving the word boxes with it."""

from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image


def degrade(img: Image.Image, words: list[dict], rng: random.Random, strength: float = 1.0) -> tuple[Image.Image, list[dict]]:
    a = np.array(img.convert("RGB"))
    h, w = a.shape[:2]

    # Small rotation + scale + shift
    angle = rng.uniform(-3.0, 3.0) * strength
    scale = rng.uniform(0.92, 1.0)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += [rng.uniform(-25, 25) * strength, rng.uniform(-25, 25) * strength]
    bg = tuple(int(c) for c in np.clip(np.array([rng.randint(200, 245)] * 3) + rng.randint(-10, 5), 0, 255))
    a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=bg)

    new_words = []
    for wd in words:
        x0, y0, x1, y1 = wd["box"]
        pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]]) @ m.T
        new_words.append({**wd, "box": [round(float(pts[:, 0].min()), 1), round(float(pts[:, 1].min()), 1),
                                        round(float(pts[:, 0].max()), 1), round(float(pts[:, 1].max()), 1)]})

    a = a.astype(np.float32)
    # Uneven lighting: a linear brightness gradient
    gx = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.9, 1.05), w)[None, :, None]
    gy = np.linspace(rng.uniform(0.85, 1.05), rng.uniform(0.75, 1.0), h)[:, None, None]
    a = a * gx * gy
    # Paper tint and contrast
    a = a * rng.uniform(0.85, 1.0) + rng.uniform(-10, 15)
    a += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(3, 10) * strength, a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    k = rng.choice([1, 3, 3, 5]) if strength >= 1 else rng.choice([1, 3])
    if k > 1:
        a = cv2.GaussianBlur(a, (k, k), 0)

    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=rng.randint(35, 75))
    buf.seek(0)
    return Image.open(buf).convert("RGB"), new_words
