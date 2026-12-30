"""Fixed architecture configuration for Jervis-lite 200M."""

from dataclasses import dataclass, asdict


@dataclass
class Jervis200MConfig:
    name: str = "Jervis-lite 200M"
    vocab_size: int = 151936
    d_model: int = 256
    n_layers: int = 16
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 2048
    max_seq: int = 2048
    memory_window: int = 256
    eternal_entries: int = 4096
    dropout: float = 0.05
    eps: float = 1e-6
    base: float = 10000.0
    phantom_rank: int = 16
    phantom_d_v: int = 16
    phantom_chunk: int = 32
    phantom_bands: int = 3
    res_scale: float = 0.9
    neuron_scale: float = 0.9
    head_dim: int = 64

    def to_dict(self):
        return asdict(self)
