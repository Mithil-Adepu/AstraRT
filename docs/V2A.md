# v2A · Single-sequence GPT inference

## Requirements and v1 limits

The v1 transformer took 9.30 ms versus 5.32 ms for PyTorch on the recorded VM.
It materialized attention scores and had no way to retain past keys and values.
Repeating it for each token would recompute the entire prefix. Target incremental
FP32 inference, cached static plans and linear attention storage.

## Design freeze · 2026-12-15

1. Trace a pre-LN GPT reference with learned token and position embeddings,
   causal multi-head self-attention, a 4D-wide GELU MLP and tied output weights.
   Export fixed weights to a non-pickle NumPy archive. Keep v1 wire compatibility
   by adding a separate native GPT graph builder using the existing kernels.
2. Compile two schedules per bucket. Prefill embeds padded rows and projects
   them as one matrix. Decode embeds one token at the current absolute position.
   Both return next-token logits. Allocate one shared workspace, one contiguous
   K/V pair per layer for the full context and one immutable set of weights.
3. Append only valid KV rows. Apply a causal prefix bound inside each attention
   tile. Track running maximum, denominator and weighted value sum. Fuse each
   residual addition with the following normalization while retaining the sum.
4. Keep sampling and the offline byte tokenizer outside native timing. Measure
   prefill and decode separately, compare against full-prefix PyTorch logits,
   poison padding, and compare modeled arithmetic intensity to measured bandwidth.

## Review

Padding must never advance the cursor. Validate all real IDs and capacity
before modifying state. Reset by invalidating the prefix. A fresh prefill
replaces the sequence. Cache plans independently of sequence contents.
One session owns one sequence. Concurrent serving and paging remain gated.

## Run locally

Follow the [build instructions](../README.md#run-the-demo) through
`make test`. In the activated environment run

```sh
export PYTHONPATH="$PWD/python:$PWD/build/release"
python python/generate.py "Astra" --tokens 12 --temperature 0.8 --top-k 10 --seed 42
python python/generate.py "Astra" --tokens 12 --checkpoint build/demo/gpt.npz
make bench-gpt
```

The first command creates a random model. Expect arbitrary byte sequences,
including invalid UTF-8 that decodes to replacement characters. The second
command uses greedy decoding without importing torch. The benchmark uses
separate seeded models and writes under `build/results/v2a`. Allow roughly
1 GiB of free temporary disk space and several GiB of memory for the large
model. See the [recorded timings and roofline](BENCHMARKS.md#v2a--prefill-and-cached-decode).

## Export and run a checkpoint

The exporter accepts the repository's `models.gpt.GPT` architecture.
Load trained parameters into that module before export to use trained
weights. Training and external checkpoint conversion are outside this release.

```python
import torch
from models.gpt import GPT
from astrart_export.gpt import export_gpt
from astrart_gpt import byte_tokenizer, generate, load, sample

torch.manual_seed(42)
model = GPT(context=128, width=64, heads=4, layers=2).eval()
export_gpt(model, "build/example.npz")

engine = load("build/example.npz", buckets=[8, 16, 32, 64, 128])
tokenizer = byte_tokenizer()
ids = tokenizer.encode("hello").ids
logits = engine.prefill(ids)
first = sample(logits)
next_logits = engine.decode(first)
print(engine.stats())
engine.reset()
new = generate(engine, ids, 8, temperature=0.8, top_k=10, seed=42)
print(tokenizer.decode(ids + new))
```

Use positive, strictly increasing buckets ending at the context limit.
Defaults start at eight, double up to capacity and include the exact limit.
Prompt IDs are a flat sequence. The native layer chooses the smallest
fitting bucket and supplies padding internally. `decode(id)` consumes one
additional token. Each call returns a vector of FP32 logits. Invalid token
IDs, an empty prefix or a full cache raise ValueError. A new prefill replaces
the old sequence. The generation helper returns only new IDs. It leaves the
last sample unconsumed, so pass that ID to decode to continue.

The CLI uses Hugging Face Tokenizers with an offline sorted ByteLevel
alphabet, no merges and no special tokens. Use the identical ID mapping
when training. Custom vocabularies can use the ID-based API directly.

## Execution and verification

- The archive stores config as six int64 values (version, capacity, width,
  heads, layers, vocabulary) and named FP32 tensors. Linear projections use
  input-major matrices. The embedding doubles as the vocabulary projection.
  FX verifies traceability. Native code builds the fixed GPT schedules
  directly from the config. There is no general FX importer for GPT.
- Keys and values use [layer, K/V, position, channel] layout and reserve
  2 × layers × capacity × width floats. A shared eight-row-group workspace
  uses 8 × capacity × width floats. The wide region holds QKV or FFN values.
  Reset changes the cursor. It does not erase old bytes.
- Attention uses 32-key tiles and rescales the running numerator and
  denominator when the row maximum changes. Causal bounds avoid reading
  invalid positions. Residual addition retains the sum for the next skip
  connection while accumulating LayerNorm statistics.
- Native allocation hooks check a prefill and decode across a bucket
  transition. The Python wrapper still allocates outputs. One decoder is
  mutable and belongs to one sequence at a time.
- The main parity test checks lengths 5 through 67 against full recomputation.
  Separate tests compare exact buckets and padded buckets with pad IDs 0
  and 255, then compare the next decoded token's logits too.
