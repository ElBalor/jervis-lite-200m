"""Jervis-lite 200M model.

Wiring only: every algorithm comes from the pip-installed Elbàlor packages.
    tokens -> embedding (r, i) -> 16 x JervisBlock -> BornReadout(logits)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import qsa
import elbalor
from mirror_dimension import EternalMemory
from phantom_gate.lm import DeltaMemory

from .config import Jervis200MConfig


class BornReadout(nn.Module):
    """log(|psi|^2) readout over the vocabulary."""

    def __init__(self, d_model, vocab_size, eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.eps = eps
        self.proj = nn.Linear(d_model, 2 * vocab_size)

    def forward(self, r):
        packed = self.proj(r)
        psi_r, psi_i = packed.chunk(2, dim=-1)
        # Compute the Born probability in float32 so fp16/bf16 cannot overflow.
        p = psi_r.float().pow(2) + psi_i.float().pow(2) + self.eps
        return torch.log(p)


class JervisBlock(nn.Module):
    """One layer: NematronBlock + Elbàlor neuron + Phantom Gate branch."""

    def __init__(self, cfg: Jervis200MConfig):
        super().__init__()
        self.cfg = cfg
        self.block = qsa.NematronBlock(
            cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
            base=cfg.base,
            memory_window=cfg.memory_window,
            learnable_resonance=True,
            n_kv_heads=cfg.n_kv_heads,
        )
        self.neuron = elbalor.ElbalorNeuron(cfg.d_model)
        self.phantom = DeltaMemory(
            cfg.d_model,
            n_head=1,
            rank=cfg.phantom_rank,
            d_v=cfg.phantom_d_v,
            chunk=cfg.phantom_chunk,
            forget="bands",
            phase="learned",
            n_bands=cfg.phantom_bands,
            slow_clock=True,
            high_precision=True,
            unit_band=True,
            read_weight=True,
        )
        # Output readout starts small, not zero, so gradients flow.
        nn.init.normal_(self.phantom.out.weight, mean=0.0, std=1e-4)
        self.res_scale = cfg.res_scale
        self.neuron_scale = cfg.neuron_scale

    def _mask_with_memory(self, attention_mask, memory):
        if attention_mask is None:
            return None
        B = attention_mask.shape[0]
        n_mem = 0
        if memory is not None and getattr(memory, "size", 0):
            n_mem = min(memory.size, self.block.attn.memory_window)
        if not n_mem:
            return attention_mask
        ones = torch.ones(B, n_mem, device=attention_mask.device,
                          dtype=attention_mask.dtype)
        return torch.cat([ones, attention_mask], dim=1)

    @staticmethod
    def _commit_pending(memory, pending):
        if memory is None or not pending:
            return
        try:
            need = pending["k_r"].shape[0]
            cap = memory.max_entries
            if memory.size + need > cap:
                keep = max(0, int(cap * 0.75) - need)
                if keep < memory.size:
                    memory.truncate(keep)
            if memory.size + need <= cap:
                memory.append(
                    pending["k_r"], pending["k_i"],
                    pending["v_r"], pending["v_i"],
                    pending.get("res_phase"),
                )
        except Exception:
            # A diary write must never kill the forward pass.
            pass

    def forward(self, r, i, tags, memory=None, attention_mask=None,
                commit=True):
        mask = self._mask_with_memory(attention_mask, memory)
        r, i, pending = self.block(r, i, tags, memory=memory,
                                   attention_mask=mask)
        r = r + self.neuron_scale * self.neuron(r)
        p_out, _ = self.phantom(r)
        r = r + self.res_scale * p_out
        if commit:
            self._commit_pending(memory, pending)
        return r, i


class Jervis200M(nn.Module):
    def __init__(self, cfg: Jervis200MConfig | None = None):
        super().__init__()
        cfg = cfg or Jervis200MConfig()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, 2 * cfg.d_model)
        self.layers = nn.ModuleList([JervisBlock(cfg) for _ in range(cfg.n_layers)])
        self.born = BornReadout(cfg.d_model, cfg.vocab_size, cfg.eps)
        # Eternal KV diaries are state, not parameters: keep them in a plain
        # Python list so they never enter state_dict / the optimizer.
        self.diaries = None
        self.attach_diaries(device="cpu")
        self._init_weights()

    def attach_diaries(self, device="cpu", dtype=torch.float32):
        cfg = self.cfg
        self.diaries = [
            EternalMemory(cfg.n_kv_heads, cfg.head_dim,
                          max_entries=cfg.eternal_entries,
                          device=str(device), dtype=dtype)
            for _ in range(cfg.n_layers)
        ]
        return self.diaries

    def reset_diaries(self):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        self.attach_diaries(device=device, dtype=dtype if dtype.is_floating_point else torch.float32)

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if self.diaries is not None:
            try:
                self.attach_diaries(device=device, dtype=dtype)
            except Exception:
                pass
        return out



    def _init_weights(self):
        # ComplexLinear already does Xavier-real / zero-imag. Make the
        # embedding small and keep the resonance alpha/beta at zero.
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        for layer in self.layers:
            rope = layer.block.attn.rope
            for name in ("alpha", "beta"):
                p = getattr(rope, name, None)
                if p is not None and p.requires_grad:
                    nn.init.zeros_(p)

    def forward(self, input_ids, labels=None, attention_mask=None,
                commit=None, return_logits=True):
        """input_ids (B,T) -> logits (B,T,V), and loss when labels are given."""
        B, T = input_ids.shape
        if T > self.cfg.max_seq:
            raise ValueError(f"sequence length {T} > max_seq {self.cfg.max_seq}")
        emb = self.embed(input_ids)
        r = emb[..., : self.cfg.d_model]
        i = emb[..., self.cfg.d_model :]
        tags = torch.arange(T, device=input_ids.device, dtype=torch.long)
        if commit is None:
            commit = self.training
        for idx, layer in enumerate(self.layers):
            mem = self.diaries[idx] if self.diaries is not None else None
            r, i = layer(r, i, tags, memory=mem,
                         attention_mask=attention_mask, commit=commit)
        logits = self.born(r + i)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        if return_logits:
            return (logits, loss) if labels is not None else logits
        return loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=64, temperature=0.0):
        """Small greedy/sampling loop for chat proof. Context stays <= max_seq."""
        self.eval()
        self.reset_diaries()
        ids = input_ids
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.cfg.max_seq:]
            logits = self(ctx, commit=False)[:, -1, :]
            if temperature <= 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, nxt], dim=1)
        return ids

    def parameter_breakdown(self):
        emb = sum(p.numel() for p in self.embed.parameters())
        layers = sum(p.numel() for p in self.layers.parameters())
        head = sum(p.numel() for p in self.born.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"embedding": emb, "layers": layers, "born_head": head,
                "total": total}
