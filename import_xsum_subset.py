#!/usr/bin/env python3
"""
Import XSum Subset
==================
Sample 1,000 examples from the XSum dataset (test split) and save them
as a JSONL file with the same schema used by cnndm_subset.jsonl:

    {"id": <int>, "article": <str>, "highlights": <str>}

Usage:
    python import_xsum_subset.py                        # default 1000 examples
    python import_xsum_subset.py --num-samples 500      # custom size
    python import_xsum_subset.py --seed 123             # custom seed
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Sample an XSum subset and save as JSONL."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of XSum examples to sample (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset shuffling (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for the output file (default: output)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "xsum_subset.jsonl"

    # Check for existing file
    if out_path.exists():
        existing = sum(1 for _ in open(out_path))
        if existing >= args.num_samples:
            print(f"[✓] {out_path} already exists with {existing} examples — skipping.")
            return
        print(f"[!] {out_path} has only {existing} examples; regenerating …")

    print(f"Loading XSum dataset (test split) …")
    ds = load_dataset("EdinburghNLP/xsum", split="test")
    ds_shuffled = ds.shuffle(seed=args.seed)
    subset = ds_shuffled.select(range(min(args.num_samples, len(ds_shuffled))))

    # XSum fields: "document", "summary", "id"
    # Map to the same schema as cnndm_subset: "id", "article", "highlights"
    records = []
    with open(out_path, "w") as f:
        for i, row in enumerate(subset):
            rec = {
                "id": i,
                "article": row["document"],
                "highlights": row["summary"],
            }
            f.write(json.dumps(rec) + "\n")
            records.append(rec)

    print(f"[✓] Saved {len(records)} XSum examples to {out_path}")


if __name__ == "__main__":
    main()
