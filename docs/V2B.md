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
