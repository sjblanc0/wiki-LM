# wiki-LM — Model Architecture

An overview of the decoder-only model in `configs/wiki-100m.toml` and `src/wikilm/model.py`.
Companion to `design.md` §4 (which has the diagram); this file explains what each
component does and why it's the current standard recipe.

## The model at a glance

A ~100.7M-parameter autoregressive transformer. It maps a sequence of token ids to a
probability distribution over the next token, trained with cross-entropy.

| config key | value | meaning |
|---|---|---|
| `vocab_size` | 32768 | token vocabulary (byte-level BPE) |
| `dim` | 768 | hidden width everywhere |
| `n_layers` | 12 | transformer blocks |
| `n_heads` / `n_kv_heads` | 12 / 4 | query heads / key-value heads (GQA 3:1) |
| `ffn_mult` | 8/3 | MLP width = 2048 = 768 × 8/3 |
| `max_seq_len` | 1024 | context length |
| `rope_theta` | 10000 | RoPE base |
| `tie_embeddings` | true | input embeddings == output head weights |

Four sizes share the architecture (the diagram shows the 100M variant):

| config | dim | layers | heads / KV | ffn | params |
|---|---|---|---|---|---|
| `wiki-100m` (small) | 768 | 12 | 12 / 4 | 2048 | ≈100.7M |
| `wiki-200m` (medium) | 1024 | 15 | 16 / 4 | 2816 | ≈202.7M |
| `wiki-650m` (large) | 1536 | 24 | 12 / 4 | 4224 | ≈683M |
| `wiki-1.5b` (massive) | 2048 | 32 | 16 / 4 | 5632 | ≈1.51B |

## The forward pass

```python
h = tok_emb(x)                          # (B,T) -> (B,T,768); tied with lm_head
for _ in range(n_layers):
    h = h + attention(rmsnorm(h))       # attention sub-layer + residual
    h = h + mlp(rmsnorm(h))             # feed-forward sub-layer + residual
logits = lm_head(rmsnorm(h))            # (B,T,768) -> (B,T,32768)
loss   = cross_entropy(logits, x[:, 1:])  # predict next token
```

Two residual (skip) connections per block — the dotted arrows in the diagram. Each
sub-layer is wrapped as `x ← x + sublayer(norm(x))` (pre-norm). The residuals are what
let gradients flow through 12+ blocks without vanishing.

---

## RMSNorm — root-mean-square normalization

```text
RMSNorm(x) = (x / sqrt(mean(x²) + ε)) ⊙ γ
```

Normalizes each hidden vector by its RMS magnitude, then rescales by a learned vector
`γ` (dim 768). Dropped the mean-centering and bias of LayerNorm → cheaper, same
stability. Applied **before** each sub-layer (pre-norm), which is why deep training stays
stable.

---

## RoPE — rotary position embedding

Position is injected by **rotating pairs of Q/K dimensions** by an angle proportional to
token position, rather than adding a position vector.

For head dim $d=64$, dimension pairs $i$ get angle
$\theta_i = m \cdot \mathrm{base}^{-2i/d}$ (base = 10000), and each pair $(x_{2i}, x_{2i+1})$
is rotated:

```text
x'_{2i}   = x_{2i}·cos(θ_i) − x_{2i+1}·sin(θ_i)
x'_{2i+1} = x_{2i}·sin(θ_i) + x_{2i+1}·cos(θ_i)
```

Because it's applied to **both** Q and K, their dot product depends only on the relative
offset $m-n$:

$$Q_m \cdot K_n = f(m-n)$$

So the model learns *relative*-position attention with no learned positional table, and
generalizes to sequence lengths beyond those seen in training.

---

## GQA — grouped-query attention

Multi-head attention has one K/V head per query head. GQA **shares** a smaller number of
K/V heads across the query heads.

Here: 12 query heads, 4 K/V heads → each K/V head serves 3 query heads. The 4 K/V heads
are broadcast (`repeat_interleave`) to 12 before the dot product.

Effect: KV cache size and memory bandwidth drop ~3× vs. full multi-head attention, with
negligible quality loss. The trade-off knob is `n_kv_heads`.

---

## SDPA — scaled dot-product attention (causal)

The attention core, computed per head:

$$A = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- The $\frac{1}{\sqrt{d_k}}$ scaling keeps softmax logits from saturating.
- Causal masking sets the upper triangle of $QK^\top$ to $-\infty$, so position $t$
  attends only to positions $\le t$ — required for next-token prediction.
- In PyTorch it's one fused call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`,
  which dispatches to the FlashAttention backend on CUDA.

---

## MLP + SwiGLU

The feed-forward sub-layer runs **per token independently** (attention mixes across
positions; the MLP does the per-position processing). It holds ~⅔ of the parameters.

SwiGLU uses two up-projections and an element-wise gate:

$$\mathrm{SwiGLU}(x) = (\mathrm{SiLU}(xW_1) \odot xW_3)\, W_2, \qquad \mathrm{SiLU}(z)=z\,\sigma(z)$$

Concretely (768 → 2048 → 768):

```text
g = silu(w1(h))    # gate   768 -> 2048
u = w3(h)          # values 768 -> 2048
h = w2(g * u)      # down   2048 -> 768
```

Better quality-per-FLOP than the older ReLU/GELU MLPs (the PaLM/Llama finding).

---

## Tied embeddings

`tok_emb` (input embedding, 32768 × 768) and `lm_head` (output projection, 768 × 32768)
share the same weight matrix — the output head is the transpose of the input embedding.
Saves ~25.2M parameters (≈25% of the model) with no measured quality loss, standard below
~1B params; all four sizes here tie them, including the 1.5B.

---

## Why this recipe

Each piece is a deliberate, well-cited choice from the 2023–2025 decoder lineage
(Llama 2/3, Gemma, Mistral): pre-norm RMSNorm, RoPE, GQA, SwiGLU MLP, tied embeddings,
causal SDPA. Together they maximize quality-per-FLOP and trainability at the ~100M scale,
which is what makes a single-GPU Wikipedia pretrain tractable.

## Conversational fine-tuning — what changes

Nothing in the architecture above changes. SFT adds no layers, no parameters, and does not
resize the embedding matrix. Three things change:

1. **Tokenizer vocabulary usage.** The four special tokens (`<|endoftext|>`, `<|user|>`,
   `<|assistant|>`, `<|end|>`) are ordinary vocab entries (ids 0–3). They occupy slots the
   BPE merges would otherwise fill; the 32,768-row embedding and tied lm_head already
   cover them. The chat tokens never appear in pretraining data, so their embeddings are
   learned during SFT.
2. **Loss.** Cross-entropy is unchanged; only the supervised positions change. Labels on
   user text and markers become `-1` (ignore_index); assistant text and `<|end|>` are
   supervised.
3. **Inference.** Generation stops on `<|end|>` (id 3) instead of running to the token
   budget.

RoPE, GQA, SwiGLU, RMSNorm, tied embeddings, and the 1024-token context are identical to
the architecture above.
