# Jervis-lite 200M (Jervis 0.2B)

**A full custom Elbàlor transformer, trained from scratch.**

Jervis-lite 200M is the small from-scratch Jervis model. It is not a fine-tune
and it is not grafted onto another checkpoint. The whole transformer is the
Elbàlor stack: complex projective attention, tag-native phase position, the
Elbàlor neuron with causal rungs, the Eternal KV diary, and Phantom Gate memory.
Every part comes from `pip install` of the Elbàlor packages.

Built by **Eric Heylel Danjuma Yaka (Elbàlor)**, S.T.A.R.L.A.B xAI, Abuja.

Training plan: pretrain from random init on **TinyStories**, then
instruction-tune. Release for benchmark at ~0.2B parameters.

Tokenizer: the **Qwen2.5 tokenizer, 151,936 tokens**, for full-word
understanding. Because the vocabulary is large, the embedding and Born head
take 155.9M of the 202.1M parameters. The remaining ~46.3M are the 16 complex
layers and their Phantom Gate branches.

---

## 1. Configuration

| Field | Value |
|---|---|
| Model name | Jervis-lite 200M (Jervis 0.2B) |
| Parameters | **202,137,392** (~202.1M) |
| Type | Decoder-only causal language model |
| Value field | Complex twin-stream (real `r` + imaginary `i`), width `D` each |
| `vocab_size` | 151,936 (Qwen2.5 tokenizer, full-word BPE) |
| `d_model` (`D`) | 256 |
| `n_layers` | 16 |
| `n_heads` | 4 (query heads) |
| `n_kv_heads` | 2 (KV heads, GQA group size 2) |
| `head_dim` | 64 |
| `d_ff` | 2,048 |
| Context length | 512 tokens |
| Attention | Complex projective QSA, no softmax, causal |
| Position | Tag-native phase RoPE + learned resonance |
| Memory window | 256 recent Eternal KV entries, per layer |
| Eternal KV diary | 4,096 entries per layer, 2 KV heads, head_dim 64 (state, not weights) |
| Causal rungs | `C_obs`, `C_do`, `C_struct` in every layer's neuron (64 x 64 complex each) |
| Phantom Gate | All 16 layers (layers 1-16), rank 16, d_v 16, 3 bands |
| LM head | Born readout `log(|psi|^2)` |
| Norm | Complex RMS norm (joint real + imaginary), pre-norm |
| Residual scale | 0.9 on attention and neuron outputs |
| Dtype | float32 / complex64 for complex weights; bf16 mixed training allowed on GPU |

---

## Recent Fixes

- **Imaginary stream now contributes to output**: `logits = born(r + i)` instead of `born(r)`. The imaginary part was previously discarded.
- **Phantom output scaled by `res_scale` (0.9)**: was added with full weight (1.0), risking domination of residual stream.
- **`_init_weights()` called in `__init__`**: weights properly initialized (embedding std=0.02, rope alpha/beta zeroed).
- **Removed unused `set_diary_commit`**: was a no-op.
- **Diary reset in eval/generate**: `model.reset_diaries()` called before each eval run and generation. Prevents diary state from leaking between samples during benchmarking.

## 2. What is NOT in this model

- **No frozen base.** No checkpoint is loaded. All 202.1M parameters train from random init.
- **No necrograft.** Nothing is grafted onto another model, so graft plumbing is not used.
- **Tokenizer is the Qwen2.5 tokenizer (151,936 tokens).** Only the tokenizer
  vocabulary is used. All model weights start from random init.
- **SNN is not part of the general transformer stack.** The PersistentSensoryEncoder
  is Jervis-specific sensory hardware. It is not part of this 200M text transformer
  and it is not one of the shared packages.

---

## 3. The stack (pip install only)

| Package | Import | What Jervis 200M takes from it |
|---|---|---|
| `qsa-attention` >= 0.3.9 | `qsa` | `NematronBlock`, `MemoryQSA` (complex projective attention, GQA), `ComplexFeedForward`, `ComplexRMSNorm` |
| `mirror-dimension` >= 0.3.3 | `mirror_dimension` | `TagNativePhaseRoPE` (tag phase + resonance), `LayeredMemory` / `EternalMemory` (Eternal KV diary) |
| `elbalor-neuron` >= 0.2.16 | `elbalor` | `ElbalorNeuron`, `ArchD_STDP_Linear` (causal rungs, forward-time counterfactual, belief write, thermal state) |
| `phantom-gate` >= 1.1.0 | `phantom_gate` | `DeltaMemory` (complex delta-rule memory, rotation forget, bands) |

```bash
pip install "qsa-attention>=0.3.9" "mirror-dimension>=0.3.3" \
            "elbalor-neuron>=0.2.16" "phantom-gate>=1.1.0"
```

The model file itself is only wiring of these classes (plus the Born readout
head). No algorithm is re-implemented in the model.

---

## 4. Parameter budget (exact)

Counts follow `sum(p.numel())` in PyTorch. A complex64 weight entry counts as
one parameter and stores two float32 numbers (real + imaginary).

| Part | Count | Params |
|---|---|---:|
| Token embedding, real + imaginary (`151936 x 2D`) | 1 | 77,791,232 |
| **Each layer** (x 16) | | **2,853,248** |
| - ComplexRMSNorm `ln1` + `ln2` | 2 | 1,024 |
| - `MemoryQSA` | | 393,344 |
| &nbsp;&nbsp;&nbsp;&nbsp;`wq` ComplexLinear `D -> D` | | 131,072 |
| &nbsp;&nbsp;&nbsp;&nbsp;`wk` ComplexLinear `D -> 2*64` | | 65,536 |
| &nbsp;&nbsp;&nbsp;&nbsp;`wv` ComplexLinear `D -> 2*64` | | 65,536 |
| &nbsp;&nbsp;&nbsp;&nbsp;`wo` ComplexLinear `D -> D` | | 131,072 |
| &nbsp;&nbsp;&nbsp;&nbsp;Tag-native resonance `alpha`, `beta` (64 each) | | 128 |
| - `ComplexFeedForward` | | 2,097,152 |
| &nbsp;&nbsp;&nbsp;&nbsp;`up` ComplexLinear `256 -> 2048` | | 1,048,576 |
| &nbsp;&nbsp;&nbsp;&nbsp;`down` ComplexLinear `2048 -> 256` | | 1,048,576 |
| - `ElbalorNeuron` | | 361,728 |
| &nbsp;&nbsp;&nbsp;&nbsp;`to_complex` Linear `256 -> 512` | | 131,584 |
| &nbsp;&nbsp;&nbsp;&nbsp;core `ArchD_STDP_Linear` complex weight `256 x 256` | 65,536 | |
| &nbsp;&nbsp;&nbsp;&nbsp;core complex bias `256` | 256 | |
| &nbsp;&nbsp;&nbsp;&nbsp;`C_proj_in` Linear `256 -> 64` | 16,384 | |
| &nbsp;&nbsp;&nbsp;&nbsp;`C_proj_out` Linear `64 -> 256` | 16,384 | |
| &nbsp;&nbsp;&nbsp;&nbsp;`ALSGate` | 256 | |
| &nbsp;&nbsp;&nbsp;&nbsp;`out_proj` Linear `512 -> 256` | 131,328 | |
| All 16 layers | 16 | 45,651,968 |
| Phantom Gate branch (all 16 layers, 37,443 each) | 16 | 599,088 |
| Born readout head `Linear 256 -> 2*151936` | 1 | 78,095,104 |
| **Total** | | **202,137,392** |

Not counted as parameters: the Eternal KV diary (buffer state, ~67 MB in
fp16 at 4,096 entries per layer), the neuron causal matrices `C_obs`, `C_do`,
`C_struct` and thermal buffers (state), and Welford domain accumulators.

---

## 5. The full model, top to bottom

```
tokens (B, T)  int64
   |
   v
Embedding (vocab -> 2D)  --->  split into  r (B,T,D)  and  i (B,T,D)
   |
   v
tags = positions (0 .. T-1)
   |
   +--> for layer L = 1 .. 16:  JervisBlock L
   |        |
   |        |  (1) ComplexRMSNorm(r, i)
   |        |  (2) MemoryQSA: [Eternal KV recent 256 | local keys/vals]
   |        |  (3) r,i += 0.9 * attention_out
   |        |  (4) ComplexRMSNorm(r, i)
   |        |  (5) ComplexFeedForward (256 -> 2048 -> 256, GELU)
   |        |  (6) r,i += ffn_out
   |        |  (7) ElbalorNeuron(r):   r += 0.9 * neuron_out(r)
   |        |      core writes C_obs, counterfactual writes C_do, C_struct commit
   |        |  (8) commit pending KV to Eternal KV diary of this layer
   |        |  (9) all layers: r += PhantomBranch(r)   (DeltaMemory residual)
   |        |
   +--------+
   |
   v
BornReadout:  psi_r, psi_i = Linear(256 -> 2*151936)(r + i)
              logits = log(psi_r^2 + psi_i^2 + 1e-6)
   |
   v
cross-entropy loss on next-token targets (pretrain)
or on assistant tokens only (instruction tuning)
```

---

## 6. Layer anatomy

Every layer is a `NematronBlock` plus the Elbàlor neuron on its residual
stream. Every layer carries a Phantom Gate branch.

### 6.1 Embedding

`nn.Embedding(151936, 2*256)` maps each token id to 512 real numbers. The
first 256 are the real stream `r`, the last 256 are the imaginary stream `i`.
Both streams are first-class and have the same width.

### 6.2 Complex RMS norm (`ln1`, `ln2`)

A complex vector is a ray on CP^(D-1). Its meaning lives in channel phases and
magnitude ratios. `ComplexRMSNorm` divides both streams by one positive real
scalar per token:

```
s = sqrt(mean_c(r^2 + i^2) + eps)
r, i = (r/s, i/s)  then  multiply by a complex per-channel gain (g_r + j*g_i)
```

This is a dilation, not a translation, so phase geometry is kept. Gain starts
at identity (`g_r = 1`, `g_i = 0`).

### 6.3 MemoryQSA: complex projective attention

`MemoryQSA(d_model=256, n_heads=4, n_kv_heads=2, memory_window=256, base=10000)`

1. **Projections.** Complex linear layers make complex Q, K, V, O.
   GQA: 4 query heads, 2 KV heads, each KV head shared by 2 query heads.
   `head_dim = 64`.
2. **Tag-native phase RoPE.** For every Q and K, each channel gets:

   ```
   theta = tag * inv_freq[c]  +  alpha[c] * atan2(i_c, r_c) + beta[c]
   ```

   `inv_freq` is fixed (base 10000, full head_dim frequency set). `alpha`,
   `beta` are learned per channel, start at zero (plain phase RoPE at step 0).
3. **Hermitian interference score** replaces `QK^T`:

   ```
   S = Q K^H
   Re(S) = q_r k_r + q_i k_i
   Im(S) = q_i k_r - q_r k_i
   ```

   The score is complex. Positive and negative contributions can cancel
   (destructive interference). A causal zero mask hides future local tokens.
4. **CP^(n-1) normalisation** replaces softmax:

   ```
   alpha = S / (||S||_2 * sqrt(d_k))     (per query row, over keys)
   ```

   No exponentials, no overflow. Phase is preserved. Memory columns are
   always visible; the local window is causal.
5. **Coherent superposition:** `H = alpha * V` as complex multiplication.
6. **Output:** complex `wo` complex linear back to width 256. Attention output
   is added to the residual stream with scale 0.9.
7. **KV diary keys.** The query/key set is `[memory ; local window]`:

   - `memory`: the most recent 256 entries of this layer's Eternal KV diary,
     already tag-rotated on disk, resonance phase re-applied.
   - `local window`: current sequence keys/values, tag-rotated.

   Keys and values that this step produces are returned as `pending` and
   committed to the diary after the layer (see 6.6).

### 6.4 Complex feed-forward

`ComplexFeedForward(d_model=256, d_ff=2048)`:

```
h_r, h_i = up(r, i)        # ComplexLinear 256 -> 2048
h_r = gelu(h_r); h_i = gelu(h_i)
dropout (0.05 during training)
ff_r, ff_i = down(h_r, h_i)   # ComplexLinear 2048 -> 256
```

The block keeps the residual: `r = r + (ff_r - r_norm)` and
`i = i + (ff_i - i_norm)` on the normalised input, so both streams change.

### 6.5 Elbàlor neuron (one per layer)

`ElbalorNeuron(d_model=256)` sits after the FFN on the real residual stream.
It is the causal core of the model, not an extra head.

**Wrapper path**

1. `to_complex`: Linear `256 -> 512`, split into real and imaginary ->
   complex tensor `c` (`complex64`).
2. Core: `ArchD_STDP_Linear(256, 256)`.
3. `ALSGate`: leaky integrate-and-fire spike gate (threshold 0.6, leak 0.1)
   with straight-through surrogate. Produces spikes and gates the complex
   activation.
4. Merge gated real + imaginary `(512)` -> `out_proj` Linear `512 -> 256`.
5. Residual: `r = r + 0.9 * neuron_out`.

**Core: Architecture D (`ArchD_STDP_Linear`)**

- Trainable complex weight `256 x 256` and complex bias `256`.
- Memory subspace: `small_dim = 64`.
- Small projections: `C_proj_in` Linear `256 -> 64`, `C_proj_out`
  Linear `64 -> 256`.
- Metabolic state: `thermal_mag`, `thermal_phase`, `phase_mem`, `fast_act`,
  `slow_act`, `delta_smooth`, complex traces `z_fast`, `z_slow`.
- Three separate causal matrices (64 x 64 complex each):
  - `C_obs` — rung 1, observational association `P(j | i)`
  - `C_do` — rung 2, interventional effect `P(j | do(i))`
  - `C_struct` — rung 3, cross-domain structural invariant
- Welford accumulators for domain-commit statistics.

**What the forward pass itself does (no helper, no external probe)**

Inside the forward call, under `torch.no_grad()`:

1. Association write into `C_obs`.
2. **Counterfactual (rung 3):** pick the most active unit. Abduct the
   residual `U = y_obs - C_proj_out(a_small @ C_obs)`. Apply
   `do(feature = 0.0)` (default) to get `y_cf = C_proj_out(a_do @ C_do) + U`.
   Compute error `y_cf - y_hat_obs`.
3. Write the counterfactual error into `C_do` as a rank-1, unit-norm update.
4. **Leaky belief override:** if `|cf_effect| / |y_hat_obs|` is larger than
   the threshold (0.5), the strongest `C_do` row is set to
   `min(tanh(err_norm), C_cap) * direction`.
5. Domain commit: `C_struct` updates from `C_do` through the Welford
   domain-variance test when `auto_commit_domain` is on.
6. Boredom gate: no write below `boredom_threshold` (0.25).
   Thermal gate: overheat threshold 0.95.

Read/rollback API on the neuron: `see` (rung 1), `do` (rung 2), `imagine`
(rung 3 query), `intervene`, `override_belief`, `forget_belief`,
`record_intervention`, `causal_snapshot`, `restore_causal`, `graph`.

**Causal matrices are state, not weights.** They ride in the model's buffer
state (saved next to the weights), not in the AdamW parameter list.

### 6.6 Eternal KV diary (per layer)

`LayeredMemory(n_layers=16, n_head=2, head_dim=64, max_entries=4096)`.

- One diary per layer, tag-addressed.
- Each entry stores: `k_r`, `k_i`, `v_r`, `v_i`, `res_phase`, `tag`
  (KV-head size, 2 heads x 64 dim, not query heads).
- Written after each layer from the `pending` KV of that step.
- Attention reads the most recent `memory_window = 256` entries per layer.
- When full, the oldest entries are retired (`truncate`) so training never
  fails mid-epoch. Shuffle does not collide: entries are addressed by tag.
- Storage: ~67 MB in fp16 for 16 layers x 4,096 entries. Saved separately
  from model weights. Can be persisted to safetensors.

### 6.7 Phantom Gate branch (all layers 1-16)

`DeltaMemory(d_model=256, n_head=1, rank=16, d_v=16, chunk=32,
forget="bands", phase="learned", n_bands=3, slow_clock=True,
high_precision=True, unit_band=True, read_weight=True)`

- Fast complex delta-rule memory: a `(rank, d_v)` complex state per layer.
- Forgetting is by rotation (`|R| = 1`), per band, with the slowest band on a
  position clock. Reversible: a rotation can be undone, a decay cannot.
- Adds a residual `r += branch(r)` on all 16 layers.
- The fast state is reset every training step, so one batch never leaks into
  the next. In eval it carries state across tokens.
- Output readout is initialized small (1e-4), not zero, so gradients flow.

### 6.8 Born readout head

`BornReadout(d_model=256, vocab_size=151936, eps=1e-6)`

```
packed = Linear(256 -> 2*151936)(r + i)
psi_r, psi_i = split(packed)
logits = log(psi_r^2 + psi_i^2 + eps)
```

Softmax over these logits is the normalised Born distribution `|psi|^2`.
The head uses the same Born geometry as the attention readout. `eps` stops
`log(0)` from producing `-inf` and NaN. No bias-free dot-product head is used.

---

## 7. What happens in one forward step (exact order)

1. Token ids -> embedding -> `r` and `i` (both `B x T x 256`).
2. `tags = arange(T)`.
3. For each layer `L = 1..16`:
   1. `rn, in_ = ComplexRMSNorm_ln1(r, i)`
   2. `dr, di, pending = MemoryQSA(rn, in_, tags, memory=diary[L])`
   3. `r, i = r + 0.9*dr, i + 0.9*di`
   4. `rn, in_ = ComplexRMSNorm_ln2(r, i)`
   5. `ff = ComplexFeedForward(rn, in_)`; `r, i` add the FFN delta
   6. `n_out = ElbalorNeuron(r)`
      Inside the neuron's forward: `C_obs`, counterfactual -> `C_do`,
      belief override, `C_struct` commit.
      `r = r + 0.9 * n_out`
   7. If training: append `pending` to `diary[L]` (retire oldest if full).
   8. Every layer `L`: `r = r + PhantomBranch_L(r)`.
4. `logits = BornReadout(r + i)` -> `B x T x 151936`.
5. Loss:
   - Pretrain: cross-entropy over all next-token targets.
   - Instruction tuning: cross-entropy on assistant tokens only
     (`ignore_index = -100` elsewhere).

---

## 8. Training

### 8.1 Stage 1: Pretrain on TinyStories

- Start: random init (Xavier real part, imaginary part zero for complex
  linears; `alpha/beta` resonance zero).
- Tokenizer: Qwen2.5 tokenizer, 151,936 tokens. TinyStories is encoded with
  it; no separate TinyStories tokenizer is trained.
- Data: TinyStories, packed sequences of length 512 with an EOS between
  stories.
- Loss: next-token cross-entropy.
- Optimizer: AdamW. Suggested: lr 3e-4, warmup 10%, cosine decay, weight decay 0.1.
- Gradient reserve: **off** during first pretraining. There is nothing to
  protect yet, so the reserve stays empty.
- Checkpoint rule: `best.pt` is kept by validation loss on a held-out split.
  Small story data overfits after the validation peak. Keep the best epoch.
- Memory: reset the Phantom Gate fast state between steps; diary is truncated
  as needed; diary buffers are state, not optimizer parameters.

### 8.2 Stage 2: Instruction tuning

- Start from the best pretrained checkpoint.
- Data: instruction pairs in chat format (system / user / assistant).
- The system prompt states the Jervis identity:
  Jervis-lite 200M of S.T.A.R.L.A.B xAI, created by Elbàlor.
- Loss on assistant tokens only. Same architecture, same stack.
- Lower lr than pretrain, 1-2 epochs, keep best by validation loss.

### 8.3 What is learned where

| Weights (trained by AdamW) | State (updated in forward, no gradients) |
|---|---|
| embedding, complex Q/K/V/O, complex FFN, norms, resonance `alpha/beta`, neuron complex weight/bias/projections, ALS gate, Phantom Gate memory params, Born head | neuron `C_obs`, `C_do`, `C_struct`, thermal/phase buffers, Welford accumulators; Eternal KV diary entries; Phantom Gate fast state |

The causal memory writes (counterfactual, belief override, domain commit)
happen during the same forward pass that computes the loss. They do not wait
for an optimizer step and do not need a training helper.

---

## 9. Release and benchmark

- Repo: `ElBalor/jervis-lite-200m` (safetensors weights, `config.json`,
  tokenizer files, model card, benchmark numbers).
- Because this is a custom architecture, loading the live neuron model needs
  the four pip packages. A standard `transformers` run cannot execute it.
- TPN Bench note: TPN Bench loads only `safetensors` / `GGUF` with standard
  Hugging Face configs and never runs custom model code. So TPN cannot run
  this architecture as-is. Benchmark numbers for Jervis 200M come from our
  own harness. A standard-architecture comparison twin is a separate release
  if needed.

---

## 10. Open items

- **Negation.** ✅ Implemented as `NegationGate` (elbalor 0.2.15+): a
  polarity sign on `C_do` (per link, `+1` asserted / `-1` negated) plus
  `ElbalorNeuron.negate` / `unnegate` / `negate_belief` / `is_negated`.
  A negated link flips the sign of its interventional effect in `do`,
  `intervene` and `imagine`, and of the stored `C_do` entry, so the
  forward-time counterfactual reflects it too. Default polarity is `+1`,
  so a neuron that never negates is bit-identical to before.
- **SNN.** `PersistentSensoryEncoder` is Jervis-specific and is not part of
  the general transformer stack or this 200M text model.
- **Tokenizer fixed.** Qwen2.5 tokenizer, 151,936 tokens, for full-word
  understanding. The config above is sized for this vocabulary. A 768-wide
  model would not fit 0.2B (embedding + head alone would be ~466M).
- **Optional: tie embedding and Born head.** Tying them frees ~78M. That
  allows a wider model (for example D=384, 16 layers, d_ff=2304, ~200.3M)
  but needs a tied Born readout class. Not used by default.

---

## 11. Code (2026-12-20)

The model, data and training code now live in this folder:

- `jervis200m/config.py` — the exact configuration above.
- `jervis200m/model.py` — `Jervis200M`, `JervisBlock`, `BornReadout`.
  Wires `qsa.NematronBlock`, `elbalor.ElbalorNeuron`,
  `phantom_gate.lm.DeltaMemory` and `mirror_dimension.EternalMemory`.
- `jervis200m/data.py` — TinyStories packing and prompt-masked SFT data.
- `jervis200m/train.py` — pretrain and SFT stages, `best.pt` by val loss.
- `jervis200m/export.py` — safetensors export with complex tensors split
  into `.__real` and `.__imag`.
- `scripts/prepare_data.py` — packed TinyStories builder.
- `tests/test_model.py` — parameter count and forward/diary tests.

Verified on CPU: total parameters = **202,137,392** (embedding 77,791,232,
layers 46,251,056, born head 78,095,104). Forward, backward and diary
commit/truncate work. One pretrain step and one SFT step run locally.

Pretrain:

```bash
python scripts/prepare_data.py --out data/tinystories_train.bin --max-stories 200000
python -m jervis200m.train --stage pretrain --data data/tinystories_train.bin \
    --out runs/pretrain --epochs 1 --lr 3e-4 --batch 4 --grad-accum 8 --max-len 512
```

Instruction tune:

```bash
python -m jervis200m.train --stage sft --data data/sft.jsonl \
    --init runs/pretrain/best.pt --out runs/sft --epochs 2 --max-len 512
```

TPN note: this architecture is custom. A safetensors file from `export.py`
stores the weights (complex split into real/imaginary), but a standard
`transformers` config cannot execute it and TPN never runs custom code. TPN
can only run a separate standard-architecture model.
