"""Prepare TinyStories packed tokens for Jervis-lite 200M pretraining.

Usage:
    python scripts/prepare_data.py --out data/tinystories_train.bin --max-stories 200000
    python scripts/prepare_data.py --out data/tinystories_val.bin --split validation
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer
from jervis200m.data import prepare_tinystories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", default="data/tinystories_train.bin")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-stories", type=int, default=None)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    meta = prepare_tinystories(tok, args.out, seq_len=args.seq_len,
                               max_stories=args.max_stories, split=args.split)
    print(meta)


if __name__ == "__main__":
    main()
