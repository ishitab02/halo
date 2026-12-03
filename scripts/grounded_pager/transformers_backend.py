"""The transformers sampling backend of the Grounded Pager eval: one causal LM on one GPU, batched generation."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TransformersBackend:
    def __init__(
        self, model_name: str, batch_size: int, temperature: float, top_p: float, top_k: int, max_new_tokens: int
    ):
        self.batch_size = batch_size
        self.generation_kwargs = {
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompts: list[list[dict]], seed: int) -> list[str]:
        """One sampled completion per prompt, in order; the draw depends on ``seed`` and on ``batch_size``."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        texts = [
            self.tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
            for prompt in prompts
        ]
        completions: list[str] = []
        for start in range(0, len(texts), self.batch_size):
            # The chat template already wrote the special tokens.
            batch = self.tokenizer(
                texts[start : start + self.batch_size], return_tensors="pt", padding=True, add_special_tokens=False
            ).to("cuda")
            output = self.model.generate(**batch, pad_token_id=self.tokenizer.pad_token_id, **self.generation_kwargs)
            new_tokens = output[:, batch["input_ids"].shape[1] :]
            completions.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        return completions
