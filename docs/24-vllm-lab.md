# Module 24 — Lab: Run vLLM and Trace a Real Request

This capstone moves from educational simulators to a live vLLM V1 server. You will launch a small model, exercise continuous batching, chunked prefill, and prefix caching, then map observed behavior to installed source code.

The objective is evidence, not merely successful text generation:

![A request crosses the API, scheduler, cache manager, and model runner](assets/module-24/request-path.svg)

## 1. Lab scope and safety

Reference hardware:

| Item | Configuration |
| --- | --- |
| GPU | NVIDIA T4, 16 GB nominal memory |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Dtype | FP16 |
| Maximum context | 2,048 tokens |
| Initial sequence limit | 8 |
| Initial token budget | 512 positions |

vLLM evolves quickly. The official installation guide identifies 0.32.0 as the final release with CUDA 12.9 binaries; later binary releases use CUDA 13. Pinning 0.32.0 is therefore a compatibility choice for a CUDA-12.9-capable T4 environment, not a universal recommendation.

Before installing, record:

```bash
nvidia-smi
python - <<'PY'
import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    prop = torch.cuda.get_device_properties(0)
    print("GPU:", prop.name)
    print("Compute capability:", prop.major, prop.minor)
    print("Memory GiB:", round(prop.total_memory / 1024**3, 2))
    print("PyTorch CUDA:", torch.version.cuda)
PY
```

The CUDA version shown by `nvidia-smi` is the driver’s supported API level; it is not necessarily the CUDA runtime bundled with PyTorch.

## 2. Create an isolated environment

```bash
python -m pip install -U uv
uv venv "$HOME/vllm-lab" --python 3.12 --seed
source "$HOME/vllm-lab/bin/activate"

export VLLM_VERSION=0.32.0
export CUDA_VARIANT=cu129
uv pip install "vllm==${VLLM_VERSION}" \
  --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}" \
  --torch-backend="${CUDA_VARIANT}"
```

Verify the installation and preserve the output in your lab notes:

```bash
python -c "import vllm; print(vllm.__version__, vllm.__file__)"
vllm serve --help | less
```

If the driver cannot support the selected wheel, update the driver or choose a documented compatible release. Do not force mismatched CUDA, PyTorch, and vLLM binaries into the same environment.

## 3. Verify flags before launch

Check version-sensitive options:

```bash
vllm serve --help | grep -E \
  'attention-backend|logging-iteration|log-requests|max-num-batched|max-num-seqs|prefix-caching'
```

The current CLI documents `--enable-log-requests` and `--enable-logging-iteration-details`. Backend support is validated against the model, dtype, head size, and compute capability. If an explicitly selected backend is rejected, use the reported reason and the installed release’s support table; do not silently assume a fallback proves the same kernel path.

## 4. Launch the server

In Terminal 1:

```bash
source "$HOME/vllm-lab/bin/activate"

vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype float16 \
  --attention-backend TRITON_ATTN \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.70 \
  --enable-prefix-caching \
  --enforce-eager \
  --enable-log-requests \
  --enable-logging-iteration-details
```

If 0.32.0 rejects a diagnostic option, consult that installation’s `vllm serve --help` and omit only the unsupported diagnostic flag. If `TRITON_ATTN` is rejected for the exact model/GPU configuration, record the error and select a backend confirmed by the installed support matrix.

Wait for the API server’s ready message. Weight loading alone does not mean cache initialization and worker startup have finished.

## 5. Experiment 1 — One request

In Terminal 2:

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain KV cache in 3 short sentences."}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

Capture the generated text, usage object, finish reason, request log, and GPU-memory snapshot.

## 6. Experiment 2 — Continuous batching

The companion notebook contains a standard-library client that submits four requests concurrently. Run the server first, then execute the client cell or export it as a script.

Evidence to collect:

- running and waiting request gauges;
- iteration-detail records showing multiple generation requests or tokens in one iteration;
- aggregate completion tokens and wall time;
- KV-cache usage during the run.

Four clients completing concurrently is not, by itself, proof that GPU tokens were batched. Iteration-level scheduler evidence is stronger.

## 7. Metrics endpoint

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E \
  'vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|prefix_cache)'
```

Metric names vary by release. Save the unfiltered `/metrics` response once, then identify the exact names exposed by your server.

![Each experiment needs a claim, observation, and stronger confirming signal](assets/module-24/evidence-ladder.svg)

## 8. Experiment 3 — Chunked prefill

Create a long prompt whose tokenized length remains below 2,048. With a 512-position iteration budget, a roughly 1,500-token prompt cannot complete prefill in one iteration.

```python
paragraph = (
    "A GPU executes many mathematical operations in parallel. "
    "A Transformer uses attention and feed-forward layers. "
    "The KV cache stores past key and value vectors. "
)
long_prompt = paragraph * 55
```

A conceptual trace is 512, 512, then 476 prompt positions. Your actual trace can differ because tokenization, other active requests, cache hits, and admission policy affect scheduling.

Do not claim chunking from prompt length alone. Confirm successive context-work iterations in the logs.

## 9. Experiment 4 — Automatic Prefix Caching

Send three sequential requests with one long identical system prompt and different user suffixes. The first request computes the prefix; later requests may reuse retained matching blocks.

Strong evidence, in descending order:

1. prefix-cache hit counters or lookup traces;
2. fewer newly computed prompt positions;
3. lower TTFT under a controlled repeated run;
4. one request merely “felt faster” — weak evidence.

Restart the server for a clean enabled-versus-disabled comparison, and keep prompt, output length, model, and generation settings constant.

![The four experiments isolate generation, batching, chunking, and reuse](assets/module-24/experiment-matrix.svg)

## 10. Locate the installed source

```bash
python - <<'PY'
from pathlib import Path
import vllm

root = Path(vllm.__file__).resolve().parent
print("vLLM version:", vllm.__version__)
print("vLLM root:", root)

paths = [
    "v1/engine/core.py",
    "v1/core/sched/scheduler.py",
    "v1/core/kv_cache_manager.py",
    "v1/worker/gpu_worker.py",
    "v1/worker/gpu/model_runner.py",
    "v1/worker/gpu_model_runner.py",
]
for relative in paths:
    candidate = root / relative
    print("FOUND" if candidate.exists() else "MISSING", candidate)
PY
```

Both model-runner paths may exist. Inspect `gpu_worker.py` imports to determine which implementation your installed configuration uses.

## 11. Trace scheduler and cache APIs

```bash
python - <<'PY'
import inspect
from vllm.v1.core.sched.scheduler import Scheduler

print(inspect.getfile(Scheduler))
print([name for name in dir(Scheduler) if "sched" in name.lower()])
print(inspect.getsource(Scheduler.schedule))
PY
```

Search for concepts rather than memorizing line numbers:

```text
running
waiting
token_budget
num_scheduled_tokens
allocate_slots
num_computed_tokens
```

Then inspect cache-manager methods:

```bash
python - <<'PY'
from vllm.v1.core.kv_cache_manager import KVCacheManager

for name in dir(KVCacheManager):
    if not name.startswith("__") and any(term in name for term in ("block", "alloc", "free", "computed")):
        print(name)
PY
```

## 12. Trace the worker and model runner

Answer these questions from the installed source:

1. Where are model weights loaded onto the GPU?
2. Where is GPU KV-cache storage initialized?
3. Where does scheduler metadata become GPU input tensors?
4. Which method performs model execution?

![The source trace follows ownership boundaries rather than fixed line numbers](assets/module-24/source-trace.svg)

The scheduler does not transfer the full historical K/V cache from CPU each iteration. The GPU worker retains the physical cache, while block and slot metadata tells attention kernels where each request’s history resides.

## 13. Troubleshooting

| Symptom | Check |
| --- | --- |
| CUDA/driver error | driver support, PyTorch CUDA runtime, and wheel variant |
| BF16 unsupported | use `--dtype float16` on T4 |
| Backend rejected | installed backend support matrix and reported validation reason |
| Startup OOM | other processes, model context, sequence limit, token budget, memory utilization |
| No batching evidence | overlapping request duration and iteration-detail logs |
| No prefix hits | exact tokenized prefix, block retention, cache identity, eviction |
| Source differs from docs | inspect the pinned installed release, not only `main` |

Monitor `nvidia-smi` before startup, during cache initialization, under load, and after shutdown. Stop the server with `Ctrl+C` when finished.

## Investigation checklist

- [ ] Record GPU, driver, PyTorch CUDA, vLLM version, and package path.
- [ ] Confirm supported CLI flags and selected attention backend.
- [ ] Generate one response and capture usage.
- [ ] Find iteration-level evidence of continuous batching.
- [ ] Observe a long prompt across multiple context iterations.
- [ ] Record prefix-cache evidence for repeated prompts.
- [ ] Locate scheduler and cache-manager methods.
- [ ] Locate the active GPU model-runner implementation.

## Mental model

```text
HTTP request
→ tokenize and enqueue
→ scheduler chooses token positions
→ KV manager secures storage
→ model runner prepares GPU inputs
→ Transformer executes
→ engine updates request state
→ API streams or returns output
```

The lab is complete only when runtime evidence and source ownership agree.

### References

- [Official GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
- [Official `vllm serve` CLI](https://docs.vllm.ai/en/latest/cli/serve/)
- [Architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [Attention backend support](https://docs.vllm.ai/en/latest/design/attention_backends/)
- [vLLM 0.32.0 V1 source](https://github.com/vllm-project/vllm/tree/v0.32.0/vllm/v1)
