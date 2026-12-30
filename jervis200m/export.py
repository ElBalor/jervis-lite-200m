"""Safetensors export for Jervis-lite 200M.

safetensors has no complex64 dtype, so every complex tensor is stored as two
real tensors: ``<name>.__real`` and ``<name>.__imag``. The loader rebuilds the
complex tensors. This file is for our own runtime and the custom-architecture
release. TPN Bench / standard transformers cannot execute it: they need a
standard HF architecture and never run custom model code.
"""

from __future__ import annotations

import json
import pathlib

import torch
from safetensors.torch import save_file, load_file

from .config import Jervis200MConfig


def export_safetensors(model, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, p in model.state_dict().items():
        t = p.detach().cpu()
        if t.is_complex():
            tensors[name + ".__real"] = t.real.contiguous().float()
            tensors[name + ".__imag"] = t.imag.contiguous().float()
        else:
            tensors[name] = t.contiguous()
    save_file(tensors, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(
        json.dumps({"model_type": "jervis200m", **model.cfg.to_dict()}, indent=2))
    return out_dir / "model.safetensors"


def load_safetensors(model, path):
    sd = load_file(str(path))
    out = {}
    bases = {k[:-8] for k in sd if k.endswith(".__real")}
    for base in bases:
        real = sd[base + ".__real"]
        imag = sd[base + ".__imag"]
        out[base] = torch.complex(real, imag)
    for k, v in sd.items():
        if not (k.endswith(".__real") or k.endswith(".__imag")):
            out[k] = v
    model.load_state_dict(out, strict=False)
    return model


def load_config(path):
    d = json.loads(pathlib.Path(path).read_text())
    d.pop("model_type", None)
    return Jervis200MConfig(**d)
