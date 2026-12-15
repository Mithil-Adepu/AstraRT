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
   them in parallel. Decode embeds one token at the current absolute position.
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
