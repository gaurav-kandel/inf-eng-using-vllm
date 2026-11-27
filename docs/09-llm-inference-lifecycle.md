# Module 09 — LLM Inference Lifecycle: From Tokenization to Generation

When you type a prompt into a language model, several different systems cooperate before you see text: a tokenizer turns characters into integer IDs, the Transformer processes those IDs on an accelerator, a vocabulary projection produces next-token scores, and a decoding loop selects one token at a time.

This chapter follows one prompt through that lifecycle with concrete tensor shapes. The practical notebook uses the small DistilGPT2 model so you can inspect a real tokenizer, hidden states, logits, generation, and a manually reused KV cache without downloading a large model.

> **Reference environment:** one GPU-backed notebook is useful for the latency experiments, but the shape calculations and most of the notebook also work on CPU. DistilGPT2 is a base text-completion model, not an instruction-tuned chatbot.

## Learning objectives

By the end of this chapter, you should be able to:

- describe how text becomes token IDs and then hidden-state tensors;
- follow tensor shapes through embeddings, attention, the MLP, and the vocabulary projection;
- distinguish logits, probabilities, greedy decoding, and sampling;
- explain why a KV cache avoids recomputing the full prefix; and
- distinguish prefill work from cached decode work and relate each to GPU behavior.

## 1. The complete lifecycle

Imagine the prompt:

> The capital of France is

The model does not manipulate this sentence directly. A typical flow is:

![The inference lifecycle from text to token selection and cached decoding](assets/module-09/inference-lifecycle.svg)

1. **Tokenize:** text becomes integer token IDs, commonly on the CPU.
2. **Embed:** each ID looks up a learned vector.
3. **Transform:** attention and MLP blocks process the sequence on the model device.
4. **Project:** the final hidden state becomes one logit per vocabulary token.
5. **Select:** greedy decoding or sampling chooses the next token ID.
6. **Repeat:** the selected token enters the next decode step until a stop condition is reached.

The continuation is determined by the model weights, tokenizer, prompt, and decoding settings. The text above is an example of the process, not a guaranteed output.

## 2. Step 1 — tokenization: text becomes numbers

An LLM receives integer IDs, not English words. A tokenizer maps text into pieces from a fixed vocabulary. A word may remain whole, split into several pieces, or include a leading space in the token representation.

For illustration only, imagine this tokenizer returns:

| Text piece | Invented token ID |
| --- | ---: |
| `The` | 101 |
| ` capital` | 205 |
| ` of` | 17 |
| ` France` | 812 |
| ` is` | 42 |

The IDs above are invented. Real boundaries and IDs depend on the tokenizer.

If one prompt produces five tokens, its input tensor has shape:

$$
\texttt{input\_ids.shape}=[1,5].
$$

Here, `1` is the batch size and `5` is the sequence length. If eight prompts are padded to 128 positions, the input shape may be `[8, 128]`; an attention mask tells the model which positions are real tokens and which are padding.

Tokenization commonly runs on the CPU. The resulting integer tensor is then moved to the device holding the model. The model’s weights may use FP16, but token IDs remain an integer dtype because they index an embedding table.

## 3. Step 2 — token IDs become embeddings

Suppose the model hidden size is 768. Each token ID selects one row from a learned embedding table:

$$
E\in\mathbb{R}^{V\times768},
$$

where `V` is the vocabulary size. With a vocabulary of 50,000 tokens, the table has shape `[50,000, 768]`.

The five IDs from the example become five vectors:

$$
[1,5]\longrightarrow[1,5,768].
$$

The first dimension remains batch size; the second is token position; the third is the hidden feature dimension. Depending on the architecture, positional information is added through learned positional embeddings or a method such as RoPE inside attention.

## 4. Step 3 — the Transformer forward pass

For the practical experiment, DistilGPT2 provides a compact real model:

| Property | Representative value |
| --- | ---: |
| Transformer blocks | 6 |
| Hidden size | 768 |
| Attention heads | 12 |
| Vocabulary size | 50,257 |
| Parameters | approximately 82 million |

For a five-token prompt, the embedding tensor is `[1, 5, 768]`. Each Transformer block preserves that outer shape:

![The Transformer preserves the batch, sequence, and hidden dimensions while changing representations](assets/module-09/transformer-shapes.svg)

1. layer normalization prepares the representation;
2. causal self-attention mixes information from permitted earlier positions;
3. a residual connection adds the attention result back;
4. an MLP or feed-forward network transforms each position; and
5. another residual connection completes the block.

The final hidden states remain `[1, 5, 768]`. A vocabulary projection then produces logits with shape `[1, 5, 50,257]`.

### Attention shapes

With 12 heads, the per-head dimension is:

$$
d_{\mathrm{head}}=\frac{768}{12}=64.
$$

For five positions, query, key, and value tensors can be viewed as:

$$
Q,K,V:[1,12,5,64].
$$

If attention scores are explicitly materialized, their shape is:

$$
[1,12,5,5].
$$

Optimized attention implementations may avoid materializing the whole score tensor. The important systems idea is that the GPU executes many matrix operations across the layers, and the token dimension controls how much parallel work is available.

## 5. Step 4 — logits become a token choice

A logit is an unnormalized score, not a probability. For the DistilGPT2-shaped example:

```python
next_token_logits = logits[:, -1, :]
```

The full logits shape is `[1, 5, 50,257]`; selecting the last position produces `[1, 50,257]`, one score for every possible next token.

For a three-token toy vocabulary:

| Candidate | Logit | Softmax probability |
| --- | ---: | ---: |
| Paris | 4.0 | 84.4% |
| London | 2.0 | 11.4% |
| Berlin | 1.0 | 4.2% |

The probabilities are the softmax of `[4, 2, 1]`, rounded for display.

- **Greedy decoding** chooses the largest logit.
- **Temperature** rescales logits before softmax; higher values make the distribution flatter.
- **Top-k or top-p filtering** removes low-probability candidates before sampling.
- **Sampling** draws a token from the remaining probability distribution.

The selected token ID is appended to the sequence and becomes input to the next autoregressive step.

## 6. Step 5 — autoregressive generation and the KV cache

An autoregressive model generates one token, then uses the growing sequence to generate another. A naive implementation would send the entire prefix through every Transformer block again at every step.

Production inference instead stores the keys and values computed for previous positions. The next decode step computes new Q/K/V for the new token, attends to the existing keys and values, and appends the new K/V entries to the cache.

![Cached decoding appends one new key and value while reusing the prefix](assets/module-09/kv-cache.svg)

The cache does not remove the need to read earlier keys and values. It removes the need to recompute their projections and earlier hidden states. This is why KV-cache capacity and memory bandwidth matter so much during generation.

## 7. Prefill versus decode

Consider one request with 128 prompt tokens and three generated tokens:

![Prefill processes the prompt in bulk; decode adds one token at a time](assets/module-09/prefill-vs-decode.svg)

- **Prefill** processes all 128 prompt tokens in one forward pass and produces the first generated token from the last prompt position.
- **Decode step 1** receives the first generated token, attends over 129 available positions, and predicts the second generated token.
- **Decode step 2** receives the second generated token, attends over 130 positions, and predicts the third generated token.

Prefill already predicts the first output token. There is no extra decode pass between the prompt forward pass and that first selected token.

For batch size 1, hidden size 768, 12 attention heads, and a 128-token prompt:

| Tensor or operation | Prefill | One cached decode step |
| --- | --- | --- |
| Input token IDs | `[1, 128]` | `[1, 1]` |
| Hidden states | `[1, 128, 768]` | `[1, 1, 768]` |
| New Q positions | 128 | 1 |
| Keys available to attention | 128 | 129 |
| Attention scores, per layer | `[1, 12, 128, 128]` | `[1, 12, 1, 129]` |
| Next-token logits | `[1, 50,257]` | `[1, 50,257]` |

### Why the GPU sees different workloads

The weight matrix in a linear layer can be the same in both phases:

$$
X_{128\times768}W_{768\times768}\quad\text{versus}\quad X_{1\times768}W_{768\times768}.
$$

Prefill offers many token rows, more parallel work, and more opportunities for weight reuse. Single-request decode has one new row and often behaves more like a memory-bandwidth-sensitive workload. Larger decode batches can increase arithmetic intensity and GPU utilization, at the cost of latency and memory pressure.

This difference is a central reason inference engines use continuous batching: they combine compatible work from requests at different points in their generation loops.

## 8. Practical lab — inspect a real DistilGPT2 pass

The companion notebook uses Hugging Face Transformers. Install the dependencies in a GPU-backed notebook or an environment with internet access:

```bash
pip install "transformers>=4.50,<6" safetensors pandas matplotlib
```

If the environment imported `transformers` before installation, restart the kernel. The model download is small compared with a production LLM, but it still requires network access the first time.

### Experiment 1 — load the model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "distilbert/distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dtype = torch.float16 if device.type == "cuda" else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=dtype,
).to(device).eval()

print("Device:", device)
print("Blocks:", model.config.n_layer)
print("Hidden size:", model.config.n_embd)
print("Attention heads:", model.config.n_head)
print("Vocabulary:", model.config.vocab_size)
print("Parameters:", sum(parameter.numel() for parameter in model.parameters()))
```

DistilGPT2 is small enough for a T4. FP16 is selected on CUDA because the T4 has efficient FP16 Tensor Core paths; CPU execution uses FP32 by default.

### Experiment 2 — inspect token IDs

```python
prompt = "The capital of France is"
encoded = tokenizer(prompt, return_tensors="pt")
print("Input text:", prompt)
print("Token IDs:", encoded["input_ids"].tolist())
print("Input shape:", tuple(encoded["input_ids"].shape))

for token_id in encoded["input_ids"][0].tolist():
    print(token_id, repr(tokenizer.decode([token_id])))

input_ids = encoded["input_ids"].to(device)
print("Device:", input_ids.device)
print("Dtype:", input_ids.dtype)
```

Do not assume that five words produce five tokens. Token boundaries are learned vocabulary pieces, and leading spaces may be part of a token.

### Experiment 3 — inspect hidden states and logits

```python
with torch.inference_mode():
    outputs = model(
        input_ids=input_ids,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )

print("Input:", tuple(input_ids.shape))
print("Hidden-state tensors:", len(outputs.hidden_states))
for index, hidden in enumerate(outputs.hidden_states):
    print(f"Hidden state {index}: {tuple(hidden.shape)}")

print("Logits:", tuple(outputs.logits.shape))
last_logits = outputs.logits[:, -1, :]
print("Next-token logits:", tuple(last_logits.shape))
```

For DistilGPT2, `hidden_states` contains the embedding-stage representation plus one output per Transformer block. Each has shape `[B, T, 768]`; logits have shape `[B, T, 50,257]`.

### Experiment 4 — select one token and generate a continuation

```python
next_id = last_logits.argmax(dim=-1, keepdim=True)
full_ids = torch.cat([input_ids, next_id], dim=1)
print("Selected token ID:", next_id.item())
print("Selected text:", repr(tokenizer.decode(next_id[0])))
print("Manual text:", tokenizer.decode(full_ids[0]))

with torch.inference_mode():
    generated = model.generate(
        input_ids,
        max_new_tokens=16,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(generated[0]))
print("Prompt tokens:", input_ids.shape[1])
print("Generated tokens:", generated.shape[1] - input_ids.shape[1])
```

`generate()` owns the repeated forward passes, token selection, cache management, and stopping conditions. The manual selection above exposes the first iteration explicitly.

### Experiment 5 — perform one cached decode step manually

The first forward pass returned `outputs.past_key_values`. Pass only the newly selected token together with that cache:

```python
with torch.inference_mode():
    decode_outputs = model(
        input_ids=next_id,
        past_key_values=outputs.past_key_values,
        use_cache=True,
        return_dict=True,
    )

second_id = decode_outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
full_ids = torch.cat([input_ids, next_id, second_id], dim=1)
print("Decode input:", tuple(next_id.shape))
print("Decode logits:", tuple(decode_outputs.logits.shape))
print("Text:", tokenizer.decode(full_ids[0]))
```

Expected shapes for this single-request step are:

| Tensor | Shape |
| --- | --- |
| Cached decode input | `[1, 1]` |
| Decode logits | `[1, 1, 50,257]` |
| Last-position logits | `[1, 50,257]` |
| Newly selected token | `[1, 1]` |

### Experiment 6 — compare prefill and generation latency

The notebook creates exactly 128 token IDs by repeating a short tokenized phrase. It measures the whole prefill call and a 32-token greedy generation call. CUDA synchronization is included when a GPU is available.

```python
def timed_run(fn):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000
```

The generation measurement includes prefill, subsequent decode passes, token selection, and host-side scheduling. It is not an isolated decode-kernel measurement. For 32 new tokens, the first generated token comes from prefill, so there are normally 31 subsequent cached decode passes.

For rigorous serving measurements, separate time to first token (TTFT), inter-token latency (ITL), total output-token throughput, CPU scheduling overhead, and GPU execution time.

## 9. KV-cache memory estimate

For a conventional full-attention Transformer, an approximate KV-cache storage formula is:

$$
2\times L\times B\times T\times H_{KV}\times D_{\mathrm{head}}\times b,
$$

where `L` is layer count, `B` is batch size, `T` is cached sequence length, `H_KV` is the number of key/value heads, `D_head` is head dimension, and `b` is bytes per value.

For DistilGPT2, using 6 layers, batch 1, 128 cached tokens, 12 heads, head dimension 64, and FP16 values:

$$
2\times6\times1\times128\times12\times64\times2
=2{,}359{,}296\ \text{bytes}\approx2.25\ \text{MiB}.
$$

That is only the tensor payload for one short sequence. Larger models, longer contexts, more concurrent requests, allocator overhead, and additional runtime state can make KV cache one of the dominant memory consumers.

## 10. Why an inference engine needs scheduling

A simple loop handles one request:

```text
prefill prompt → decode token → decode token → decode token → return
```

A production server may have hundreds of requests with different prompt lengths, generation lengths, and cache occupancy. It must decide:

- which requests can share a batch at this step;
- how much GPU memory each request can reserve;
- how to schedule prefill work alongside decode work; and
- how to keep the GPU busy without exhausting KV-cache memory.

These are systems-engineering problems around the same Transformer computation. Techniques such as continuous batching and paged KV-cache allocation make the hardware more useful under variable request traffic.

## 11. Knowledge check

<details>
<summary>1. How is the first generated token normally predicted?</summary>

From the logits at the last prompt position produced by prefill. A separate decode pass is not required for that first token.

</details>

<details>
<summary>2. What is usually passed to the next cached decode step?</summary>

Only the newly generated token, together with the cached keys and values from earlier positions.

</details>

<details>
<summary>3. With 12 heads and hidden size 768, what is the head dimension?</summary>

`768 / 12 = 64`.

</details>

<details>
<summary>4. Why is prefill often more compute-intensive than single-request decode?</summary>

Prefill processes many token positions together, exposing more parallel work and more opportunities to reuse weights. Single-request decode introduces only one new row at a time.

</details>

## Mental model

Text becomes IDs; IDs become hidden states; hidden states become vocabulary scores; one token is selected; and the selected token is fed back into a loop. Prefill handles the prompt in bulk, while cached decode advances the sequence one token at a time. The model weights are the same, but the workload shape, memory traffic, and scheduling problem are different.

## References

- [DistilGPT2 model and configuration](https://huggingface.co/distilbert/distilgpt2)
- [Hugging Face text generation](https://huggingface.co/docs/transformers/main_classes/text_generation)
- [Hugging Face KV cache strategies](https://huggingface.co/docs/transformers/main/en/kv_cache)
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
