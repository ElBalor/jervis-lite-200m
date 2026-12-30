"""Train Jervis-lite 200M: pretrain on TinyStories, then instruction-tune."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time

import torch
from torch.utils.data import DataLoader

from .config import Jervis200MConfig
from .model import Jervis200M
from .data import PackedBinDataset, SFTDataset, make_collate

IDENTITY = (
    "You are Jervis-lite 200M of S.T.A.R.L.A.B xAI, created by Elbàlor."
)


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_data(args, tokenizer):
    if args.stage == "pretrain":
        ds = PackedBinDataset(args.data, seq_len=args.max_len)
        if args.val_data:
            train = ds
            val = PackedBinDataset(args.val_data, seq_len=args.max_len)
        else:
            n_val = max(1, int(len(ds) * args.val_frac)) if args.val_frac > 0 else 0
            val = torch.utils.data.Subset(ds, range(len(ds) - n_val, len(ds))) if n_val else None
            train = torch.utils.data.Subset(ds, range(0, len(ds) - n_val))
        collate = make_collate(tokenizer.pad_token_id or tokenizer.eos_token_id)
    else:
        ds = SFTDataset(args.data, tokenizer, max_len=args.max_len)
        n_val = max(1, int(len(ds) * args.val_frac)) if args.val_frac > 0 else 0
        val = torch.utils.data.Subset(ds, range(len(ds) - n_val, len(ds))) if n_val else None
        train = torch.utils.data.Subset(ds, range(0, len(ds) - n_val))
        collate = make_collate(tokenizer.pad_token_id or tokenizer.eos_token_id)
    return train, val, collate


def load_checkpoint(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    diary_sd = ckpt.get("diaries")
    if diary_sd and model.diaries is not None:
        try:
            for i, mem in enumerate(model.diaries):
                prefix = f"memory.{i}."
                sub = {k[len(prefix):]: v for k, v in diary_sd.items()
                       if k.startswith(prefix)}
                if sub:
                    mem.load_state_dict(sub)
        except Exception as exc:  # noqa: BLE001
            log(f"[load] diary state skipped: {type(exc).__name__}: {exc}")
    return ckpt


def model_payload(model, extra):
    diaries = {}
    if model.diaries is not None:
        for i, mem in enumerate(model.diaries):
            for k, v in mem.state_dict().items():
                diaries[f"memory.{i}.{k}"] = v.contiguous().clone()
    return {
        "model": {k: v.detach().cpu().contiguous().clone()
                  for k, v in model.state_dict().items()},
        "diaries": diaries,
        "cfg": model.cfg.to_dict(),
        **extra,
    }


@torch.no_grad()
def eval_loss(model, loader, device, max_batches=16):
    was_training = model.training
    model.eval()
    model.reset_diaries()
    total, n = 0.0, 0
    for ids, labels, mask in loader:
        if n >= max_batches:
            break
        ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
        _, loss = model(ids, labels=labels, attention_mask=mask, commit=False)
        total += float(loss)
        n += 1
    if was_training:
        model.train()
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "sft"], default="pretrain")
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-data", default=None)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", default="runs/pretrain")
    ap.add_argument("--init", default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_seed(args.seed)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Jervis200MConfig(max_seq=args.max_len)
    model = Jervis200M(cfg)
    if args.init:
        load_checkpoint(model, args.init)
        log(f"[load] init from {args.init}")
    else:
        model._init_weights()
    params = [p for p in model.parameters() if p.requires_grad]

    train_ds, val_ds, collate = build_data(args, tok)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=args.stage == "pretrain",
                              collate_fn=collate, drop_last=False, num_workers=0)
    val_loader = (DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                             collate_fn=collate, num_workers=0)
                  if val_ds is not None else None)
    device = torch.device(args.device)
    model.to(device)

    # pretrain defaults: lr 3e-4; sft defaults: lower lr
    if args.stage == "sft" and args.lr == 3e-4:
        args.lr = 5e-5
        args.weight_decay = 0.01

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_frac))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log(f"[train] Jervis-lite 200M {sum(p.numel() for p in params):,} params "
        f"· {args.stage} · {len(train_ds)} train / {len(val_ds) if val_ds else 0} val "
        f"· batch {args.batch} x accum {args.grad_accum} · lr {args.lr}")

    best_val = None
    history = []
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        for i, (ids, labels, mask) in enumerate(train_loader):
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            if args.bf16 and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(ids, labels=labels, attention_mask=mask)
            else:
                _, loss = model(ids, labels=labels, attention_mask=mask)
            (loss / args.grad_accum).backward()
            running += float(loss.detach())
            seen += 1
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(train_loader):
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if math.isfinite(gnorm):
                    opt.step()
                    sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if args.log_every and (step % args.log_every == 0):
                    mem = ""
                    if device.type == "cuda":
                        mem = f" · gpu {torch.cuda.memory_allocated() / 2**30:.2f}GiB"
                    log(f"  epoch {epoch+1}/{args.epochs} step {step}/{total_steps} "
                        f"loss {running/max(seen,1):.4f}{mem} ({time.time()-t0:.0f}s)")
                if args.max_steps and step >= args.max_steps:
                    break
        mean = running / max(seen, 1)
        val = eval_loss(model, val_loader, device) if val_loader is not None else None
        history.append({"epoch": epoch + 1, "loss": round(mean, 4),
                        "val": round(val, 4) if val is not None else None,
                        "lr": float(sched.get_last_lr()[0])})
        log(f"[epoch {epoch+1}] loss {mean:.4f} val {val if val is None else round(val,4)}")
        extra = {"epoch": epoch + 1, "stage": args.stage}
        torch.save(model_payload(model, extra), out_dir / "last.pt")
        if val is None or best_val is None or val < best_val:
            best_val = val if val is not None else mean
            torch.save(model_payload(model, extra), out_dir / "best.pt")
            (out_dir / "best_cfg.json").write_text(json.dumps(cfg.to_dict(), indent=2))
            log(f"[save] best.pt (val {best_val:.4f})")
        (out_dir / "metrics.json").write_text(
            json.dumps({"history": history, "best_val": best_val,
                        "params": sum(p.numel() for p in params)}, indent=2))
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
