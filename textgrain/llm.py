"""Offline Transformers adapter with independent sampling and watermark randomness."""

import os
import time
from dataclasses import asdict

import numpy as np

from .core import WatermarkConfig, detect, embed, entropy


def truncate_distribution(logits, temperature=1.0, top_p=1.0):
    if not np.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("temperature > 0 and 0 < top_p <= 1 are required")
    logits = np.asarray(logits, dtype=np.float64) / temperature
    if logits.ndim != 1 or not np.all(np.isfinite(logits)):
        raise ValueError("Expected finite one-dimensional logits")
    p = np.exp(logits - logits.max())
    p /= p.sum()
    if top_p < 1:
        order = np.argsort(-p, kind="stable")
        # Retain the first token crossing the nucleus mass threshold.
        remove = np.cumsum(p[order]) - p[order] >= top_p
        p[order[remove]] = 0
        p /= p.sum()
    return p


class LocalLanguageModel:
    def __init__(self, model_path, device="auto"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(4)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process")
        self.device = device
        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        # DistilGPT2 is small enough for float32. Avoid adding quantization error
        # to the transport/distribution-preservation experiments.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
            dtype=torch.float32, attn_implementation="eager",
        ).to(device).eval()
        self.vocab_size = self.model.config.vocab_size

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def probabilities(self, token_ids, temperature=1.0, top_p=1.0):
        """A full-prefix reference used in fixed-context information experiments."""
        ids = list(token_ids) or [self.tokenizer.eos_token_id]
        with self.torch.inference_mode():
            out = self.model(input_ids=self.torch.tensor([ids], device=self.device), use_cache=False)
        logits = out.logits[0, -1].float().cpu().numpy()
        return truncate_distribution(logits, temperature, top_p)

    def generate(self, prompt, *, max_new_tokens=128, beta=0.1, seed=0,
                 key=b"textgrain-course-demo", config=None, temperature=1.0,
                 top_p=0.95, mask_repeated=True, min_new_tokens=0):
        config = config or WatermarkConfig()
        if not isinstance(min_new_tokens, int) or not 0 <= min_new_tokens <= max_new_tokens:
            raise ValueError("min_new_tokens must be an integer between zero and max_new_tokens")
        rng = np.random.default_rng(seed)
        prompt_ids = self.encode(prompt) or [self.tokenizer.eos_token_id]
        limit = getattr(self.model.config, "max_position_embeddings", 2048)
        if len(prompt_ids) + max_new_tokens > limit:
            raise ValueError("Requested generation exceeds the model context length")
        history, tokens, diagnostics, seen = prompt_ids.copy(), [], [], set()
        past = None
        current = self.torch.tensor([prompt_ids], device=self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            for _ in range(max_new_tokens):
                out = self.model(input_ids=current, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[0, -1].float().cpu().numpy().astype(np.float64, copy=True)
                if len(tokens) < min_new_tokens and self.tokenizer.eos_token_id is not None:
                    eos_id = self.tokenizer.eos_token_id
                    logits[eos_id] = logits.min() - 1000.0
                p = truncate_distribution(logits, temperature, top_p)
                context = tuple(history[-config.context_width :])
                masked = mask_repeated and context in seen
                seen.add(context)
                if beta > 0 and not masked:
                    q, coupling, _ = embed(p, context, key, config, beta)
                    row = coupling.diagnostics()
                else:
                    q = p
                    row = {"requested_beta": beta, "target_beta": 0.0, "achieved_beta": 0.0,
                           "entropy_loss": 0.0, "token_entropy": float(entropy(p)),
                           "converged": True, "status": "masked" if masked else "unwatermarked"}
                row["masked"] = masked
                row["fixed_column_entropy"] = float(entropy(q))
                token = int(rng.choice(self.vocab_size, p=q))
                row["sampled_token"] = token
                row["base_surprisal"] = float(-np.log(p[token]))
                diagnostics.append(row)
                tokens.append(token)
                history.append(token)
                if token == self.tokenizer.eos_token_id:
                    break
                current = self.torch.tensor([[token]], device=self.device)
        elapsed = time.perf_counter() - started
        detection = detect(tokens, vocab_size=self.vocab_size, key=key, config=config, prompt_tokens=prompt_ids)
        text = self.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {"prompt": prompt, "prompt_token_ids": prompt_ids, "token_ids": tokens,
                "text": text, "beta": beta, "seed": seed, "config": asdict(config),
                "temperature": temperature, "top_p": top_p, "mask_repeated": mask_repeated,
                "min_new_tokens": min_new_tokens,
                "seconds": elapsed, "diagnostics": diagnostics, "detection": asdict(detection),
                "token_roundtrip_matches": self.encode(text) == tokens}
