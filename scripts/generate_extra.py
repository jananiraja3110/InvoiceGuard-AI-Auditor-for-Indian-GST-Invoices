"""Generate the v2 additions without touching the original splits.

Usage: python scripts/generate_extra.py [--out data/synthetic] [--seed 2027]

Uses its own seed, vendors and buyers, so train/val/test/audit written by generate_data.py stay
byte-identical and old and new results can be compared on the same test data.

  train_extra          procedurally varied layout TR (training only), half photo-style
  test_unseen2_clean   second held-out layout T7, clean    (never trained on)
  test_unseen2_photo   second held-out layout T7, photo-style
"""

import argparse
import random
import shutil
from pathlib import Path

from invoiceguard.synth.generator import build_buyers, build_vendors, generate_split
from invoiceguard.synth.render import EXTRA_TRAIN_TEMPLATES, HOLDOUT2_TEMPLATES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--test", type=int, default=60)
    args = ap.parse_args()
    out = Path(args.out)
    rng = random.Random(args.seed)
    tr_vendors = build_vendors(rng, EXTRA_TRAIN_TEMPLATES, 40)
    t7_vendors = build_vendors(rng, HOLDOUT2_TEMPLATES, 8)
    buyers = build_buyers(rng, 25)
    for name, count, vendors, photo in [("train_extra", args.train, tr_vendors, 0.5),
                                        ("test_unseen2_clean", args.test, t7_vendors, 0.0),
                                        ("test_unseen2_photo", args.test, t7_vendors, 1.0)]:
        d = out / name
        shutil.rmtree(d, ignore_errors=True)
        generate_split(d, count, vendors, buyers, rng, photo, name)
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
