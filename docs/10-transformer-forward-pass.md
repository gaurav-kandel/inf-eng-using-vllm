# Module 10 — Transformer Forward Pass: Shapes, FLOPs, and GPU Work

This chapter goes inside one GPT-2-style Transformer block. The goal is not only to name attention and MLPs, but to trace the tensors, count the dominant matrix operations, and measure how those operations behave on the device.

The running example uses two sequences of 128 tokens, hidden size 768, 12 attention heads, and a 4× MLP width of 3,072. The companion notebook builds the block with PyTorch, prints intermediate shapes, benchmarks its major components, and compares prefill-like and decode-like matrix shapes.

> **Reference environment:** one NVIDIA T4 is useful for the CUDA measurements, but the block and CPU-safe benchmark paths also run on CPU. The weights are random; this is a systems experiment, not a language-quality test.

## Learning objectives

By the end of this chapter, you should be able to:

- follow Q, K, and V from a fused projection to per-head tensors;
- calculate the dominant FLOPs in attention, output projection, and MLP stages;
- explain why MLP projections can dominate arithmetic at moderate sequence lengths;
- implement a shape-visible Transformer block with a causal attention kernel; and
- interpret microbenchmark results without assuming FLOPs alone predict latency.

## 1. Running dimensions

| Symbol | Value | Meaning |
| --- | ---: | --- |
| `B` | 2 | batch size |
| `T` | 128 | tokens per sequence |
| `D` | 768 | hidden size |
| `H` | 12 | attention heads |
| `D_head` | 64 | `D / H` |
| `D_mlp` | 3,072 | 4 × `D` |
| `M` | 256 | flattened token rows, `B × T` |

The input tensor is:

$$
X:[2,128,768].
$$

For a linear layer, the implementation can flatten the batch and sequence dimensions into 256 independent rows:

$$
X_{\mathrm{flat}}:[256,768].
$$

The output of the block returns to `[2, 128, 768]`, which lets multiple blocks stack without changing the hidden-state contract.

## 2. One block at a glance

![A GPT-style Transformer block preserves the outer hidden-state shape](assets/module-10/transformer-block-flow.svg)

The block follows this shape-preserving path:

1. normalize the input;
2. project the normalized states to Q, K, and V;
3. split heads and perform causal attention;
4. combine heads and apply an output projection;
5. add the attention residual;
6. normalize again and expand through the MLP;
7. apply the activation and contract back to the hidden size; and
8. add the MLP residual.

The exact order of normalization differs between architectures. The notebook uses a GPT-style pre-normalization arrangement to make the two residual branches explicit.

## 3. Stage A — fused QKV projection

The model creates three representations:

- **Query (Q):** what information a position seeks;
- **Key (K):** what information a position offers for matching; and
- **Value (V):** what content can be transferred.

The separate equations are:

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
$$

Each weight matrix has shape `[768, 768]`, so each result has shape `[2, 128, 768]`.

An implementation can concatenate the weights and calculate one larger GEMM:

$$
W_{QKV}:[768,2304]
$$

$$
[256,768]\times[768,2304]=[256,2304].
$$

The result is split along its last dimension into Q, K, and V. Combining the projections does not change the mathematical output; it can reduce launch overhead and expose a larger, more efficient matrix multiplication.

![A fused QKV projection creates one large matrix result before splitting it into heads](assets/module-10/qkv-projection.svg)

### QKV FLOPs

A dense matrix multiplication uses approximately:

$$
2MKN\ \text{FLOPs}.
$$

One projection costs:

$$
2\times256\times768\times768\approx302\ \text{million FLOPs}.
$$

The fused projection costs:

$$
2\times256\times768\times2304\approx906\ \text{million FLOPs}.
$$

The fused operation has the same arithmetic as three separate projections, but the kernel and memory behavior can be better.

## 4. Stage B — split Q, K, and V into heads

Starting with `Q: [2, 128, 768]`, split the hidden dimension into 12 heads of 64 features:

$$
[2,128,768]\rightarrow[2,128,12,64].
$$

Then transpose sequence and head dimensions:

$$
\boxed{[2,12,128,64]}.
$$

The general layout is `[B, H, T, D_head]`.

![Head splitting changes layout from batch-token-hidden to batch-head-token-head-dimension](assets/module-10/attention-heads.svg)

Reshape and transpose may initially produce views with different strides rather than copying every element. A later operation may require contiguous storage or perform a layout transformation internally. Shape and memory layout are related, but they are not the same property.

## 5. Stage C — causal attention

For one head, Q and K have shape `[128, 64]`. Their product is:

$$
[128,64]\times[64,128]=[128,128].
$$

Every query position receives a score for every key position. Across batches and heads:

$$
\boxed{\mathrm{scores}:[2,12,128,128]}.
$$

Decoder-only attention applies a causal mask so position `i` cannot use information from a future position `j > i`. The output is:

$$
O=\operatorname{softmax}\left(\frac{QK^\mathsf{T}}{\sqrt{64}}+\mathrm{mask}\right)V.
$$

The output per head is `[128, 64]`; across all heads it is `[2, 12, 128, 64]`.

### Attention FLOPs

The two principal matrix products have approximately equal work:

$$
\mathrm{QK^\mathsf{T}}:2BHT^2D_{\mathrm{head}},
$$

$$
\mathrm{Attention}\times V:2BHT^2D_{\mathrm{head}}.
$$

Together:

$$
4BHT^2D_{\mathrm{head}}
=4\times2\times128^2\times768
\approx100.7\ \text{million FLOPs}.
$$

This dense count treats all query-key pairs as arithmetic, even though causal masking may let optimized kernels skip some work. It also excludes scaling, masking, softmax, and layout overhead.

At `T=128`, the QKV projections require about 906 million FLOPs while the two attention products require about 101 million. Attention is not automatically the most expensive part of every Transformer workload. Its quadratic dependence on `T` becomes increasingly important for long prefill sequences.

## 6. Stage D — combine heads and project

Reorder and concatenate the head outputs:

$$
[2,12,128,64]\rightarrow[2,128,12,64]\rightarrow[2,128,768].
$$

The output projection uses `W_O: [768, 768]`:

$$
[256,768]\times[768,768]=[256,768].
$$

Its approximate arithmetic is:

$$
2\times256\times768^2\approx302\ \text{million FLOPs}.
$$

Adding the attention branch to the input is elementwise and keeps shape `[2, 128, 768]`.

## 7. Stage E — normalization and residuals

In a pre-normalization block:

$$
A=\mathrm{Attention}(\mathrm{LN}(X)),\qquad X_1=X+A.
$$

LayerNorm computes statistics across the hidden dimension for each token position. Residual addition combines equal-shaped tensors. Neither operation changes the shape.

Their arithmetic is small relative to the large GEMMs, but they still involve memory movement and kernel launches. During small-batch decode, those fixed costs can become a meaningful part of latency, which is why inference implementations often fuse normalization, bias, activation, or residual operations when possible.

## 8. Stage F — the MLP

A GPT-2-style MLP expands and contracts the hidden representation:

$$
768\rightarrow3072\rightarrow768.
$$

The two projections are:

$$
[256,768]\times[768,3072]=[256,3072],
$$

$$
[256,3072]\times[3072,768]=[256,768].
$$

The activation preserves `[256, 3072]`. Each projection costs:

$$
2\times256\times768\times3072\approx1.208\ \text{billion FLOPs}.
$$

Together, the MLP projections require approximately 2.416 billion FLOPs—substantially more than the attention matrix products for this 128-token example.

Modern LLMs often use gated SwiGLU-like feed-forward networks instead of GELU MLPs. The exact projections and FLOP count then change, but large feed-forward matrix operations remain central to the workload.

## 9. Main FLOP accounting

![Approximate main matrix FLOPs for the running Transformer block](assets/module-10/flop-accounting.svg)

| Operation | Output shape | Approximate FLOPs |
| --- | --- | ---: |
| Fused QKV projection | `[2,128,2304]` | 0.906B |
| QKᵀ | `[2,12,128,128]` | 0.050B |
| Attention × V | `[2,12,128,64]` | 0.050B |
| Output projection | `[2,128,768]` | 0.302B |
| MLP expansion | `[2,128,3072]` | 1.208B |
| MLP contraction | `[2,128,768]` | 1.208B |
| **Total** | `[2,128,768]` | **3.724B** |

For this shape, the MLP accounts for about 65% of the main dense-matrix FLOPs. FLOPs still do not determine runtime by themselves: memory reuse, layout, kernel choice, launch overhead, and Tensor Core eligibility all matter.

## 10. Practical lab — implement one complete block

The companion notebook defines the same dimensions and uses `torch.nn.functional.scaled_dot_product_attention`. PyTorch chooses an available attention backend based on device, dtype, and shape. Do not assume that a kernel available on a newer GPU is available on a T4.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyTransformerBlock(nn.Module):
    def __init__(self, d_model=768, n_heads=12, mlp_ratio=4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_ratio * d_model)
        self.fc2 = nn.Linear(mlp_ratio * d_model, d_model)

    def split_heads(self, tensor):
        batch, tokens, _ = tensor.shape
        tensor = tensor.reshape(batch, tokens, self.n_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def forward(self, x, show_shapes=False):
        batch, tokens, hidden = x.shape
        normalized = self.ln1(x)
        qkv = self.qkv(normalized)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = map(self.split_heads, (q, k, v))
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=0.0
        )
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.reshape(batch, tokens, hidden)
        x = x + self.out_proj(attended)
        expanded = self.fc1(self.ln2(x))
        activated = F.gelu(expanded)
        y = x + self.fc2(activated)
        if show_shapes:
            print("Input:", tuple(x.shape))
            print("Combined QKV:", tuple(qkv.shape))
            print("Q:", tuple(q.shape))
            print("K:", tuple(k.shape))
            print("V:", tuple(v.shape))
            print("Attention:", tuple(attended.shape))
            print("MLP expanded:", tuple(expanded.shape))
            print("Output:", tuple(y.shape))
        return y
```

The expected shapes for `B=2`, `T=128`, `D=768`, and `H=12` are:

```text
Input: (2, 128, 768)
Combined QKV: (2, 128, 2304)
Q, K, V: (2, 12, 128, 64)
Attention: (2, 128, 768)
MLP expanded: (2, 128, 3072)
Output: (2, 128, 768)
```

The block temporarily expands the representation, but the output hidden dimension returns to 768. Q, K, and V are created by one large projection and rearranged for attention; Python does not launch one matrix multiplication per head.

## 11. Measure the individual components

The notebook benchmarks the large matrix operations separately:

- fused QKV projection;
- attention output projection;
- MLP expansion;
- MLP contraction; and
- scaled dot-product attention.

Its timing helper uses CUDA events and synchronization on a GPU, and `perf_counter` on CPU. The component times will not necessarily sum to whole-block latency because the full block also performs normalization, reshapes, activation, softmax, residual additions, and framework dispatch.

When attention has fewer FLOPs than a projection but does not run proportionally faster, investigate memory access, kernel choice, Tensor Core utilization, shape, and launch overhead. FLOPs estimate workload size; measurements reveal what is slow in the current implementation.

## 12. Prefill-like versus decode-like shapes

The same weight matrix sees very different row counts:

![Prefill and decode use the same projection weights with different token-row counts](assets/module-10/prefill-decode-shapes.svg)

| Workload | Input shape | Flattened GEMM rows |
| --- | --- | ---: |
| Prefill, 2 × 128 tokens | `[2,128,768]` | 256 |
| Cached decode, 2 × 1 token | `[2,1,768]` | 2 |

The notebook sweeps `T` over `[1, 8, 32, 128, 512]` for a projection from 768 to 3,072. It reports latency and achieved TFLOP/s. As row count increases, the GPU may use the same weight projection more efficiently because it has more parallel work and better opportunity for reuse.

This isolates a linear projection. A real cached decode step also reads the KV cache and performs attention over prior positions, so the experiment is a shape intuition—not a whole-model serving benchmark.

## 13. Interactive FLOP calculator

The notebook includes a function that recomputes the main dense-matrix work for any sequence length `T`, holding `B=2`, `D=768`, `H=12`, and `D_mlp=3072` fixed:

```python
def block_flops(batch, tokens, hidden, heads, mlp_width):
    head_dim = hidden // heads
    rows = batch * tokens
    qkv = 2 * rows * hidden * (3 * hidden)
    qk = 2 * batch * heads * tokens * tokens * head_dim
    av = qk
    output = 2 * rows * hidden * hidden
    mlp_up = 2 * rows * hidden * mlp_width
    mlp_down = 2 * rows * mlp_width * hidden
    return {
        "QKV": qkv,
        "QK^T": qk,
        "attention × V": av,
        "output": output,
        "MLP": mlp_up + mlp_down,
    }
```

Projection and MLP work grow approximately linearly with `T`; dense prefill attention grows approximately with `T²`. This is why long-context inference needs careful attention kernels and memory planning.

## 14. Where tensor memory goes

For the running example in FP16, individual tensor payloads are approximately:

| Tensor | Shape | Storage |
| --- | --- | ---: |
| Input `X` | `[2,128,768]` | 384 KiB |
| Combined QKV | `[2,128,2304]` | 1.125 MiB |
| Attention scores, if materialized | `[2,12,128,128]` | 768 KiB |
| MLP expanded | `[2,128,3072]` | 1.5 MiB |
| Output | `[2,128,768]` | 384 KiB |

These are not a peak-memory report. Real attention kernels may use FP32 intermediates or avoid storing the full score matrix. Allocators, model weights, KV cache, workspaces, and framework state also contribute to peak memory.

Efficient GPU execution is both arithmetic and data movement. A smaller tensor can still be expensive if it causes an extra allocation, synchronization, or poorly coalesced access.

## 15. Knowledge check

<details>
<summary>1. What is the Q shape after splitting `[2,128,768]` across 12 heads?</summary>

`[2, 12, 128, 64]`.

</details>

<details>
<summary>2. Why can a combined QKV projection be faster than three separate projections?</summary>

It can use one larger GEMM and reduce kernel-launch and dispatch overhead. It does not reduce the total mathematical FLOPs by itself.

</details>

<details>
<summary>3. Which main matrix operations dominate this example at T=128?</summary>

The two MLP projections together account for about 2.416B of the 3.724B main matrix FLOPs.

</details>

<details>
<summary>4. Why does attention become more important as prefill length grows?</summary>

Dense QKᵀ and attention-times-V work grows quadratically with sequence length, while the projection and MLP work grows approximately linearly.

</details>

## Mental model

Flatten batch and token rows for GEMMs, fuse QKV when practical, split the hidden dimension into heads, apply causal attention, combine heads, and pass through the wide MLP. The block returns to its original hidden shape, but its runtime depends on FLOPs, shape, memory layout, kernel implementation, and launch overhead together.

## References

- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch scaled dot-product attention tutorial](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)
- [Hugging Face GPT-2 architecture](https://huggingface.co/docs/transformers/model_doc/gpt2)
- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135)
