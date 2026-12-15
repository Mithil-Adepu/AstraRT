# v2B · Paged KV storage

## Scope and freeze · 2026-12-15

v2A reserves two FP32 vectors per layer per context slot, even for a short
sequence. Its eight-layer run reserved 3.5 MiB per 64-token context. At
mixed lengths this caps the number of live sequences under a fixed budget.
The primary comparison is **reserved KV payload bytes at equal work**.
Also report live bytes, unused tails, free capacity and latency, including
workloads where paging loses. Keep v2A available as the control.

## Design review

- Share one weight set, one workspace and immutable schedules. Interleave
  independent sequences synchronously. Serialize all paged operations so
  reclamation cannot race attention. Concurrent serving remains out of scope.
- A physical block stores K and V for every layer over a fixed token span.
  Map logical block numbers to physical indices via a table per sequence.
  Allocate from a free list. Never share blocks. Use monotonic handles to
  reject stale IDs even after all their physical pages are recycled.
- Validate the entire request and check available capacity before growing.
  Failed appends leave the cursor, table and pool unchanged. Return all pages
  on free. Do not clear pages on reuse. Only initialized prefixes are readable.
- Preserve the online softmax reduction across noncontiguous blocks. Avoid
  gathering a full prefix. Check logits against the contiguous engine and
  full-prefix torch. Exercise odd page sizes, bucket transitions, exhaustion,
  interleaved frees and repeated reuse. Check ownership independently.

## Using the Python API

Follow the [build guide](../README.md#run-the-demo) through `make test`.
Use the existing [GPT export format](V2A.md) or create a random demo
checkpoint with these commands in the activated environment.

```sh
export PYTHONPATH="$PWD/python:$PWD/build/release"
python python/generate.py "Astra" --tokens 1
```

Then run the following from the repository root. A single engine keeps the
weights and workspace while the two handles advance independently.

```python
from astrart_gpt import byte_tokenizer, load_paged, sample

pool = load_paged("build/demo/gpt.npz", blocks=8, block_tokens=4)
tokenizer = byte_tokenizer()
live = {}
try:
    for text in ["hello", "Astra"]:
        handle, logits = pool.create(tokenizer.encode(text).ids)
        live[handle] = logits
    for _ in range(6):
        for handle, logits in live.items():
            live[handle] = pool.append(handle, sample(logits))
    print(pool.stats())
    assert pool.check()
finally:
    for handle in live:
        pool.free(handle)
assert pool.stats()["free_blocks"] == 8
```

- `create(prompt, pad=0)` accepts a nonempty list of token IDs and returns
  a handle and next-token logits. Only valid tokens occupy pages.
- `append(handle, token)` consumes one token and returns the next logits.
  Sequence length cannot exceed the checkpoint's context limit. Use the
  same tokenizer and token vocabulary as the checkpoint.
- `free(handle)` synchronously returns every owned block. Handles are local
  to one decoder and never reused during its lifetime. A stale handle,
  double free, bad token or context overflow raises ValueError.
- Pool exhaustion raises MemoryError. Free another sequence and retry.
  An unsuccessful append leaves the old prefix intact.
- `stats()` exposes capacity, free blocks, active sequences, valid tokens,
  unused tail slots and bytes reserved for KV and workspace. `check()`
  walks all owners, tables and free IDs to verify an exact partition.
  Run this diagnostic outside timed inference.

## Memory layout and limits

Each layer stores separate K and V planes, each indexed by physical
block, token within block and channel. A block ID reserves the corresponding
slice of every plane. Logical position p maps to table[p // block_tokens]
and row p % block_tokens. Attention resolves these offsets within each
32-key tile, even when a tile crosses several pages. The mask prevents
reading stale entries after reuse. Reclamation does not erase old bytes.

KV payload bytes = blocks × block_tokens × layers × 2 × width × 4.
Choose a positive block size at most the model context. The default is 16.
For simultaneous lengths, sum the individual lengths rounded up to whole
blocks. Leave headroom for future appends. A pool can be smaller than one
full context. It stays allocated until the engine is destroyed.

A sequence reserves table entries at creation, up to the smaller of the
pool size and the maximum blocks in one context. Successful native appends
do not allocate, including at a block boundary. Python still constructs
the output array. Sequence creation allocates metadata. A mutex covers
the complete forward pass, including page access. Calls are serialized.
This version supports neither shared-prefix reference counts nor continuous
batching. There is no eviction or automatic spilling.

## Verification

`make sanitize` runs the v1, v2A and v2B checks. `make bench-paged`
replays eight live sequences at four page sizes and writes CSV and JSON
under `build/results/v2b`. See [the measurements](BENCHMARKS.md#v2b--mixed-length-kv-storage).
The tests cover 5,000 randomized directory operations, concurrent release
and append attempts, failed-growth retry, stale handles, block reuse and
full-prefix numerical parity across five block sizes.
