"""Prepare SFT data for Jervis-lite 200M from 4B CMD dataset.

Converts jervis_cmd_merged.jsonl (4B format) to 200M SFT format (chat messages).
Usage:
    python scripts/prepare_sft.py --input /path/to/jervis_cmd_merged.jsonl --out data/sft.jsonl --max 5000
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to 4B CMD dataset (jervis_cmd_merged.jsonl)")
    ap.add_argument("--out", default="data/sft.jsonl")
    ap.add_argument("--max", type=int, default=5000, help="Max examples to convert")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(args.input, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if count >= args.max:
                break
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            messages = d.get("messages", [])
            answer = d.get("answer", "")

            # Build chat messages with user + assistant
            chat = []
            for m in messages:
                chat.append({"role": m["role"], "content": m["content"]})
            if answer:
                chat.append({"role": "assistant", "content": answer})

            if len(chat) >= 2:
                fout.write(json.dumps({"messages": chat}, ensure_ascii=False) + "\n")
                count += 1

    print(f"Converted {count} examples to {out_path}")


if __name__ == "__main__":
    main()
