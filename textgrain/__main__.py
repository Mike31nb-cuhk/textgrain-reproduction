"""Small offline CLI; detection from token records needs no language model."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .core import WatermarkConfig, detect


def main():
    parser = argparse.ArgumentParser(description="Educational textGrain implementation")
    sub = parser.add_subparsers(dest="command", required=True)
    detector = sub.add_parser("detect", help="Detect from saved token IDs or plain text")
    inputs = detector.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--record", type=Path, help="A JSON or JSONL generation record")
    inputs.add_argument("--text-file", type=Path)
    detector.add_argument("--record-index", type=int, default=0)
    detector.add_argument("--vocab-size", type=int, help="Required for a token record without vocabulary metadata")
    detector.add_argument("--tokenizer-path", type=Path, help="Local tokenizer directory; no model weights needed")
    detector.add_argument("--key", default="textgrain-course-demo", help="Public demonstration key")
    detector.add_argument("--alpha", type=float, default=.01)
    detector.add_argument("--blocks", type=int, default=16)
    detector.add_argument("--columns", type=int, default=16)
    detector.add_argument("--context-width", type=int, default=4)
    detector.add_argument("--details", action="store_true", help="Include every token score and position")
    generator = sub.add_parser("generate", help="Generate one watermarked sample using a local model")
    generator.add_argument("--model-path", type=Path, required=True)
    generator.add_argument("--prompt", required=True)
    generator.add_argument("--output", type=Path, required=True)
    generator.add_argument("--beta", type=float, default=.1)
    generator.add_argument("--max-new-tokens", type=int, default=128)
    generator.add_argument("--seed", type=int, default=20261105)
    generator.add_argument("--key", default="textgrain-course-demo")
    generator.add_argument("--blocks", type=int, default=16)
    generator.add_argument("--columns", type=int, default=16)
    generator.add_argument("--context-width", type=int, default=4)
    generator.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.command == "detect":
        if args.record:
            if args.record_index < 0:
                parser.error("record-index must be nonnegative")
            lines = args.record.read_text().splitlines()
            try:
                record = json.loads(args.record.read_text())
            except json.JSONDecodeError:
                if args.record_index >= len(lines):
                    parser.error("record-index is out of range")
                record = json.loads(lines[args.record_index])
            config = WatermarkConfig(**record["config"])
            vocab_size = args.vocab_size or record.get("vocab_size")
            if not vocab_size:
                parser.error("Supply --vocab-size (50257 for the saved DistilGPT2 experiments)")
            tokens, prompt = record["token_ids"], record["prompt_token_ids"]
        else:
            if args.tokenizer_path is None:
                parser.error("Plain text detection requires --tokenizer-path")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True, trust_remote_code=False)
            config = WatermarkConfig(args.blocks, args.columns, args.context_width)
            tokens = tokenizer.encode(args.text_file.read_text(), add_special_tokens=False)
            # The exact output vocabulary should be supplied if it differs from
            # tokenizer.vocab_size; added special IDs can matter for other models.
            vocab_size = args.vocab_size or tokenizer.vocab_size
            prompt = None
        result = detect(tokens, vocab_size=vocab_size, key=args.key.encode(), config=config,
                        prompt_tokens=prompt, alpha=args.alpha)
        payload = asdict(result)
        if not args.details:
            payload.pop("scores")
            payload.pop("positions")
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        if args.output.exists():
            parser.error("Output exists; choose a new path")
        from .llm import LocalLanguageModel
        model = LocalLanguageModel(args.model_path, device=args.device)
        result = model.generate(args.prompt, max_new_tokens=args.max_new_tokens, beta=args.beta,
                                seed=args.seed, key=args.key.encode(),
                                config=WatermarkConfig(args.blocks, args.columns, args.context_width))
        result["vocab_size"] = model.vocab_size
        result["model_path"] = str(args.model_path)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        print(result["text"])
        print(f"\nDetection p-value: {result['detection']['p_value']:.6g}; saved to {args.output}")


if __name__ == "__main__":
    main()
