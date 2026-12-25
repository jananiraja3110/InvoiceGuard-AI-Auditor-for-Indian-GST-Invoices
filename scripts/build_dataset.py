"""Run OCR on every generated image and label OCR words by aligning them to the gold word boxes.

Usage: python scripts/build_dataset.py [--src data/synthetic] [--out data/processed] [--workers 4]
Writes one JSONL per split. Each record keeps the OCR words (pixel boxes), their aligned labels,
the gold invoice and the seeded-error metadata, so training and evaluation reuse the same OCR.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

SPLITS = ["train", "val", "test_seen_clean", "test_seen_photo", "test_unseen_clean", "test_unseen_photo", "audit"]


def process(label_path: str) -> dict:
    from invoiceguard.extraction.align import align_labels
    from invoiceguard.ocr import ocr_image

    label_path = Path(label_path)
    rec = json.loads(label_path.read_text(encoding="utf-8"))
    img_path = label_path.parent.parent / rec["image"]
    img = Image.open(img_path).convert("RGB")
    t = time.perf_counter()
    words, skew = ocr_image(img)
    ocr_s = time.perf_counter() - t
    boxes = [list(map(lambda v: round(float(v), 1), w.box)) for w in words]
    labels = align_labels(boxes, rec["words"])
    out = {k: v for k, v in rec.items() if k != "words"}
    out.update(image=str(img_path.as_posix()), width=img.width, height=img.height, skew=skew, ocr_seconds=round(ocr_s, 3),
               words=[{"text": w.text, "box": b, "score": round(w.score, 3), "label": lab}
                      for w, b, lab in zip(words, boxes, labels, strict=True)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/synthetic")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="ONNX threads per worker (default: cores / workers)")
    ap.add_argument("--splits", nargs="*", default=SPLITS)
    ap.add_argument("--limit", type=int, default=0, help="only the first N documents per split (for benchmarking)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Workers inherit this; without a cap every worker starts one thread per core and they thrash.
    os.environ["OCR_THREADS"] = str(args.threads or max(1, (os.cpu_count() or 4) // args.workers))
    with ProcessPoolExecutor(args.workers) as ex:
        for split in args.splits:
            files = sorted(str(p) for p in (Path(args.src) / split / "labels").glob("*.json"))
            if args.limit:
                files = files[: args.limit]
            t = time.time()
            recs = []
            for k, r in enumerate(ex.map(process, files, chunksize=2), start=1):
                recs.append(r)
                if k % 100 == 0:
                    print(f"  {split}: {k}/{len(files)} ({k / (time.time() - t):.2f} docs/s)", flush=True)
            with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs)
            print(f"{split}: {len(recs)} docs in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
