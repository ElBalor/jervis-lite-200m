"""CMD-SFT for Jervis-lite 200M: distill Elbalor neuron via ground truth.

The 200M model has no grafts --- the Elbalor neuron IS the causal memory,
integrated into every JervisBlock. CMD trains the neuron weights directly:
prompt hidden states are pushed toward answer hidden states via MSE on the
neuron's forward output. Causal memory buffers update as free side effects.

No generation. No scoring. No groups. Ground truth as target.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import math

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_rows(path):
    return [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def cache_layer_r(model, input_ids, device):
    """Cache real-part hidden states r at each layer."""
    r_vals = [None] * (len(model.layers) + 1)
    r = model.embed(input_ids)[..., :model.cfg.d_model]
    r_vals[0] = r.detach().clone()
    i = model.embed(input_ids)[..., model.cfg.d_model:]
    tags = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long)
    mems = model.diaries
    for idx, layer in enumerate(model.layers):
        mem = mems[idx] if mems is not None else None
        r, i = layer(r, i, tags, memory=mem, commit=False)
        r_vals[idx + 1] = r.detach().clone()
    return r_vals


def reset_diaries(model):
    model.reset_diaries()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sft.jsonl"))
    ap.add_argument("--out", default="/kaggle/working/jervis-200m-cmd")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    from jervis200m.model import Jervis200M, Jervis200MConfig
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Jervis200M(Jervis200MConfig())
    model.to(device)

    # Freeze everything except neuron and phantom weights
    for name, p in model.named_parameters():
        if "neuron" in name or "phantom" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    rows = load_rows(args.data)
    print(f"examples: {len(rows)}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "jervis-200m-cmd-checkpoint"

    warmup_steps = 500
    total_steps = len(rows)
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_idx = 0
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        start_idx = ckpt.get("step", 0)
        model.load_state_dict(ckpt["model_state"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        print(f"resuming from example {start_idx}")

    for idx in range(start_idx, len(rows)):
        row = rows[idx]
        # Extract prompt and answer from SFT format
        messages = row.get("messages", [])
        prompt = ""
        answer = ""
        for m in messages:
            if m["role"] == "user":
                prompt = m["content"]
            elif m["role"] == "assistant":
                answer = m["content"]

        if idx % 100 == 0:
            print(f"EXAMPLE {idx+1}/{len(rows)}  lr={scheduler.get_last_lr()[0]:.2e}")

        reset_diaries(model)

        # Build prompt and answer texts
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        answer_text = prompt_text + answer

        prompt_ids = tok(prompt_text, return_tensors="pt").input_ids.to(device)
        answer_ids = tok(answer_text, return_tensors="pt").input_ids.to(device)

        prompt_r = cache_layer_r(model, prompt_ids, device)
        answer_r = cache_layer_r(model, answer_ids, device)

        optimizer.zero_grad()
        total_loss = None
        n_layers = len(model.layers)

        for layer_idx in range(n_layers):
            ph = prompt_r[layer_idx + 1] if layer_idx + 1 < len(prompt_r) else None
            ah = answer_r[layer_idx + 1] if layer_idx + 1 < len(answer_r) else None
            if ph is None or ah is None:
                continue

            min_seq = min(ph.shape[1], ah.shape[1])
            ph = ph[:, :min_seq, :]
            ah = ah[:, :min_seq, :]

            # Distill neuron output: prompt -> answer
            student = model.layers[layer_idx].neuron(ph)
            with torch.no_grad():
                target = model.layers[layer_idx].neuron(ah).detach()

            min_seq2 = min(student.shape[1], target.shape[1])
            student = student[:, :min_seq2, :]
            target = target[:, :min_seq2, :]

            loss = F.mse_loss(student.float(), target.float(), reduction="mean")
            if total_loss is None:
                total_loss = loss
            else:
                total_loss = total_loss + loss

        if total_loss is not None and total_loss.requires_grad:
            total_loss = total_loss / max(1, n_layers)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            if idx % 10 == 0:
                print(f"  ex {idx+1}: loss={total_loss.item():.4f}")
        else:
            if idx % 100 == 0:
                print("  (no loss computed)")

        model.eval()

        if (idx + 1) % args.checkpoint_every == 0:
            torch.save({
                "step": idx + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, checkpoint_path)
            print(f"  CHECKPOINT saved at example {idx+1}")

    # Save final
    torch.save({
        "step": len(rows),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, checkpoint_path)

    import torch as _t
    _t.save(model.state_dict(), out_dir / "jervis-200m-cmd.pt")
    print(f"\nDONE. {len(rows)} examples processed.")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
