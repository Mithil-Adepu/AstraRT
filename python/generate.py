"""Offline generation demo. The optional fixture has random weights."""

import argparse
from pathlib import Path
from astrart_gpt import byte_tokenizer, generate, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument(
        "--precision", choices=["fp32", "fp16", "bf16", "int8"], default="fp32"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tokenizer = byte_tokenizer()
    ids = tokenizer.encode(args.prompt).ids
    if not ids:
        parser.error("prompt cannot be empty")
    path = args.checkpoint
    if path is None:
        try:
            import torch
        except ImportError:
            parser.error(
                "install astrart[export] for demo weights or pass --checkpoint"
            )
        from astrart_export.model import GPT
        from astrart_export.gpt import export_gpt

        torch.manual_seed(args.seed)
        path = Path("build/demo/gpt.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        export_gpt(GPT().eval(), path)
        print("Using random demo weights. Output tests the runtime only.")
    try:
        engine = load(path, precision=args.precision)
        if engine.vocab != tokenizer.get_vocab_size():
            parser.error("the built-in byte tokenizer requires a 256-token checkpoint")
        new = generate(
            engine,
            ids,
            args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
    except ValueError as e:
        parser.error(str(e))
    print("Generated IDs", new)
    print("Text", repr(tokenizer.decode(ids + new)))


if __name__ == "__main__":
    main()
