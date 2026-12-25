"""Generate all synthetic datasets.

Usage: python scripts/generate_data.py [--out data/synthetic] [--scale 1.0]

Splits
  train, val          templates T1–T5, half photo-style
  test_seen_clean     templates T1–T5, clean renders
  test_seen_photo     templates T1–T5, photo-style
  test_unseen_clean   held-out template T6 (new wording and layout), clean
  test_unseen_photo   held-out template T6, photo-style
  audit               chronological stream over all templates with seeded errors and duplicates
"""

import argparse
import random
import shutil
from pathlib import Path

from invoiceguard.synth.generator import build_buyers, build_vendors, generate_audit_stream, generate_split
from invoiceguard.synth.render import HOLDOUT_TEMPLATES, TRAIN_TEMPLATES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-audit", action="store_true", help="regenerate only the audit stream (own vendors and seed)")
    args = ap.parse_args()
    out = Path(args.out)
    rng = random.Random(args.seed)
    n = lambda k: max(2, int(k * args.scale))  # noqa: E731

    if args.only_audit:
        arng = random.Random(args.seed + 1)
        d = out / "audit"
        shutil.rmtree(d, ignore_errors=True)
        generate_audit_stream(d, n(240), build_vendors(arng, TRAIN_TEMPLATES + HOLDOUT_TEMPLATES, 2),
                              build_buyers(arng, 25), arng)
        print(f"audit: {n(240)}")
        return

    seen = build_vendors(rng, TRAIN_TEMPLATES, 8)
    unseen = build_vendors(rng, HOLDOUT_TEMPLATES, 8)
    buyers = build_buyers(rng, 25)
    audit_vendors = build_vendors(rng, TRAIN_TEMPLATES + HOLDOUT_TEMPLATES, 2)

    plan = [("train", n(600), seen, 0.5), ("val", n(100), seen, 0.5),
            ("test_seen_clean", n(80), seen, 0.0), ("test_seen_photo", n(80), seen, 1.0),
            ("test_unseen_clean", n(60), unseen, 0.0), ("test_unseen_photo", n(60), unseen, 1.0)]
    for name, count, vendors, photo in plan:
        d = out / name
        shutil.rmtree(d, ignore_errors=True)
        generate_split(d, count, vendors, buyers, rng, photo, name)
        print(f"{name}: {count}")
    d = out / "audit"
    shutil.rmtree(d, ignore_errors=True)
    generate_audit_stream(d, n(240), audit_vendors, buyers, rng)
    print(f"audit: {n(240)}")


if __name__ == "__main__":
    main()
