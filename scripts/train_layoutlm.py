"""Fine-tune LayoutLMv3 for invoice word labelling.

Usage: python scripts/train_layoutlm.py [--epochs 12] [--batch 4] [--lr 3e-5]
Reads data/processed/{train,val}.jsonl (OCR words + aligned labels), keeps the checkpoint with the
best validation entity F1 in models/layoutlmv3-invoice, and writes reports/training_log.json.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from seqeval.metrics import classification_report, f1_score
from seqeval.scheme import IOB2
from torch.utils.data import DataLoader, TensorDataset

from invoiceguard.extraction.labels import LABEL2ID, LABELS
from invoiceguard.extraction.layoutlm import BASE_MODEL, encode, get_processor, normalize_box


def load(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def tensorize(processor, recs):
    cols = {k: [] for k in ("input_ids", "attention_mask", "bbox", "pixel_values", "labels")}
    truncated = 0
    for r in recs:
        img = Image.open(r["image"]).convert("RGB")
        texts = [w["text"] for w in r["words"]]
        boxes = [normalize_box(w["box"], r["width"], r["height"]) for w in r["words"]]
        labels = [LABEL2ID[w["label"]] for w in r["words"]]
        enc = encode(processor, img, texts, boxes, labels)
        if len({i for i in enc.word_ids(0) if i is not None}) < len(texts):
            truncated += 1
        for k in cols:
            cols[k].append(enc[k][0])
    return TensorDataset(*[torch.stack(cols[k]) for k in cols]), truncated


def to_iob(seq):
    """Word labels -> IOB2 so seqeval scores whole entities."""
    out, prev = [], "O"
    for lab in seq:
        out.append("O" if lab == "O" else ("I-" if lab == prev else "B-") + lab)
        prev = lab
    return out


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for ids, mask, bbox, pix, labels in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), bbox=bbox.to(device),
                           pixel_values=pix.to(device)).logits
        pred = logits.argmax(-1).cpu()
        for p, t in zip(pred, labels, strict=True):
            keep = t != -100
            y_true.append(to_iob([LABELS[i] for i in t[keep].tolist()]))
            y_pred.append(to_iob([LABELS[i] for i in p[keep].tolist()]))
    return f1_score(y_true, y_pred, mode="strict", scheme=IOB2), y_true, y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="models/layoutlmv3-invoice")
    ap.add_argument("--reports", default="reports", help="where training_log.json and val_token_report.txt go")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--train-splits", nargs="+", default=["train"],
                    help="training files in --data (v2 uses: train train_extra); val.jsonl is always the validation set")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)  # noqa: E702
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import LayoutLMv3ForTokenClassification, get_linear_schedule_with_warmup

    processor = get_processor(BASE_MODEL)
    train_ds, tr_trunc = tensorize(processor, [r for s in args.train_splits for r in load(Path(args.data) / f"{s}.jsonl")])
    val_ds, va_trunc = tensorize(processor, load(Path(args.data) / "val.jsonl"))
    print(f"train {len(train_ds)} (truncated {tr_trunc}), val {len(val_ds)} (truncated {va_trunc}), device {device}", flush=True)

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID).to(device)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=8, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    log, best = [], -1.0
    out = Path(args.out)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t, total = time.time(), 0.0
        for ids, mask, bbox, pix, labels in train_dl:
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), bbox=bbox.to(device),
                             pixel_values=pix.to(device), labels=labels.to(device)).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        f1, y_true, y_pred = evaluate(model, val_dl, device)
        entry = {"epoch": epoch, "train_loss": round(total / len(train_dl), 4), "val_entity_f1": round(f1, 4),
                 "seconds": round(time.time() - t, 1)}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if f1 > best:
            best = f1
            model.save_pretrained(out)
            processor.save_pretrained(out)
            report = classification_report(y_true, y_pred, mode="strict", scheme=IOB2, digits=3)
            Path(args.reports).mkdir(parents=True, exist_ok=True)
            (Path(args.reports) / "val_token_report.txt").write_text(report)
        # Written every epoch so an interrupted run still leaves a log next to its best checkpoint.
        Path(args.reports).mkdir(parents=True, exist_ok=True)
        (Path(args.reports) / "training_log.json").write_text(json.dumps({"args": vars(args), "best_val_entity_f1": best,
                                                                "truncated": {"train": tr_trunc, "val": va_trunc},
                                                                "epochs": log}, indent=2))
    print(f"best val entity F1 {best:.4f}\n{report}")


if __name__ == "__main__":
    main()
