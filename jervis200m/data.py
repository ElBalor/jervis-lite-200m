"""Datasets for Jervis-lite 200M pretraining and instruction tuning."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch


def prepare_tinystories(tokenizer, out_path, seq_len=512, max_stories=None,
                        split="train"):
    """Tokenize TinyStories and pack it into one uint32 binary file.

    Stories are separated by the tokenizer EOS token. The file holds
    ``n_chunks * (seq_len + 1)`` tokens so every sample gives both the
    input tokens and the next-token targets with no extra shift logic.
    """
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    eos = tokenizer.eos_token_id
    buf = []
    n_tok = 0
    n_story = 0
    stride = seq_len + 1
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for row in ds:
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            buf.extend(ids)
            buf.append(eos)
            n_tok += len(ids) + 1
            n_story += 1
            while len(buf) >= stride * 1024:
                take = (len(buf) // stride) * stride
                np.asarray(buf[:take], dtype=np.uint32).tofile(f)
                del buf[:take]
            if max_stories and n_story >= max_stories:
                break
        take = (len(buf) // stride) * stride
        if take:
            np.asarray(buf[:take], dtype=np.uint32).tofile(f)
    meta = {"seq_len": seq_len, "stride": stride, "tokens": n_tok,
            "stories": n_story, "tokenizer": getattr(tokenizer, "name_or_path", "")}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class PackedBinDataset(torch.utils.data.Dataset):
    """Fixed-length next-token windows over a packed uint32 token file."""

    def __init__(self, path, seq_len=512):
        self.path = str(path)
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.tokens = np.memmap(self.path, dtype=np.uint32, mode="r")
        self.n = max(0, len(self.tokens) // self.stride)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        start = idx * self.stride
        chunk = np.asarray(self.tokens[start:start + self.stride], dtype=np.int64)
        ids = torch.from_numpy(chunk[:-1].copy())
        labels = torch.from_numpy(chunk[1:].copy())
        return {"input_ids": ids, "labels": labels}


def build_sft_examples(rows, tokenizer, max_len=512):
    """Turn chat ``messages`` rows into prompt-masked next-token examples.

    Loss is computed on assistant tokens only; prompt tokens have label -100.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = []
    for row in rows:
        msgs = row["messages"]
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True)
        answer = msgs[-1]["content"]
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        ans_ids = tokenizer.encode(answer, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            ans_ids = ans_ids + [tokenizer.eos_token_id]
        ids = prompt_ids + ans_ids
        labels = [-100] * len(prompt_ids) + ans_ids
        if len(ids) > max_len:
            ids = ids[-max_len:]
            labels = labels[-max_len:]
        if not any(x != -100 for x in labels):
            continue
        examples.append({"input_ids": ids, "labels": labels})
    return examples


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        self.examples = build_sft_examples(rows, tokenizer, max_len)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def make_collate(pad_token_id):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        B = len(batch)
        ids = torch.full((B, max_len), pad_token_id, dtype=torch.long)
        labels = torch.full((B, max_len), -100, dtype=torch.long)
        mask = torch.zeros((B, max_len), dtype=torch.long)
        for row, ex in enumerate(batch):
            n = len(ex["input_ids"])
            ids[row, :n] = torch.as_tensor(ex["input_ids"])
            labels[row, :n] = torch.as_tensor(ex["labels"])
            mask[row, :n] = 1
        return ids, labels, mask
    return collate
