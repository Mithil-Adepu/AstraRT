"""Teacher-forced logit drift and perplexity on a byte-tokenized text file."""

import argparse
import json
from pathlib import Path

import numpy as np

from astrart_gpt import byte_tokenizer, load

MODES = ("fp32", "fp16", "bf16", "int8")


def score(logits, reference, targets):
    x = np.asarray(logits, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if x.ndim != 2 or ref.shape != x.shape or len(targets) != len(x) or not len(x):
        raise ValueError("expected matching nonempty logit matrices and next tokens")
    if not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("nonfinite logits")
    if np.min(targets) < 0 or np.max(targets) >= x.shape[1]:
        raise ValueError("target out of range")
    delta = x - ref
    shifted = x - x.max(axis=1, keepdims=True)
    loss = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(x)), targets]
    return dict(
        tokens=len(x),
        perplexity=float(np.exp(loss.mean())),
        mean_abs=float(np.abs(delta).mean()),
        max_abs=float(np.abs(delta).max()),
        rmse=float(np.sqrt(np.mean(delta**2))),
        top1_agreement=float((x.argmax(1) == ref.argmax(1)).mean()),
    )


def predict(engine, ids, prompt=1):
    """Return the prediction for each target from ids[prompt:] in order."""
    if not 0 < prompt < len(ids) <= engine.capacity + 1:
        raise ValueError("invalid prompt or sequence length")
    result = [engine.prefill(ids[:prompt])]
    for token in ids[prompt:-1]:
        result.append(engine.decode(token))
    return np.stack(result)


def evaluate(path, ids):
    if len(ids) < 2:
        raise ValueError("need at least two tokens")
    rows = {}
    for mode in MODES:
        engine = load(path, precision=mode)
        if engine.vocab != 256:
            raise ValueError("expected a 256-token byte vocabulary")
        # Carry one token over so each target is counted exactly once.
        cap = engine.capacity
        logits = np.concatenate(
            [predict(engine, ids[i : i + cap + 1]) for i in range(0, len(ids) - 1, cap)]
        )
        if mode == "fp32":
            reference = logits
        rows[mode] = score(logits, reference, ids[1:])
        del engine
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("text", type=Path)
    args = parser.parse_args()
    tokens = byte_tokenizer().encode(args.text.read_text(encoding="utf-8")).ids
    print(json.dumps(evaluate(args.checkpoint, tokens), indent=2))


if __name__ == "__main__":
    main()
