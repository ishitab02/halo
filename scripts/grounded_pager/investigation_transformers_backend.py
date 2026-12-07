"""In-process ``transformers`` agent backend for ``investigation_eval_local.py``: ``AutoModelForCausalLM`` in bf16
with SDPA attention and sorted active-episode batching."""

import json
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.grounded_pager.eval import Sampling
from scripts.grounded_pager.investigation_eval_local import TurnOutput, parse_hermes_turn

_PRESERVED_CONTROL_TAGS = frozenset({"<tool_call>", "</tool_call>", "<think>", "</think>"})


def _eos_token_ids(model: Any, tokenizer: Any) -> frozenset[int]:
    ids: set[int] = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple, set)):
        ids.update(int(token_id) for token_id in gen_eos)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return frozenset(ids)


def _supports_wire_form_arguments(tokenizer: Any, tools: list[dict[str, Any]] | None) -> bool:
    """Whether the chat template writes wire-form JSON string arguments verbatim rather than needing a mapping."""
    probe_args = {"service": "probe"}
    wire = json.dumps(probe_args, separators=(",", ":"))
    kwargs = {"tokenize": False, **({"tools": tools} if tools is not None else {})}

    def render(arguments: Any) -> str | None:
        conv = [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "id": "call_0", "function": {"name": "read_logs", "arguments": arguments}}],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "r"},
        ]
        try:
            return tokenizer.apply_chat_template(conv, **kwargs)
        except Exception:
            return None

    as_text = render(wire)
    as_mapping = render(probe_args)
    return as_text is not None and (as_mapping is None or as_text == as_mapping or wire in as_text)


def _prepare_conversation(conversation: list[dict[str, Any]], *, wire_form_arguments: bool) -> list[dict[str, Any]]:
    if wire_form_arguments:
        return conversation
    prepared: list[dict[str, Any]] = []
    for msg in conversation:
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            prepared.append(msg)
            continue
        updated_calls = []
        for call in tool_calls:
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        updated_calls.append({**call, "function": {**fn, "arguments": parsed}})
                        continue
                except json.JSONDecodeError:
                    pass
            updated_calls.append(call)
        prepared.append({**msg, "tool_calls": updated_calls})
    return prepared


def _trim_and_decode(
    tokenizer: Any,
    token_ids: list[int],
    eos_ids: frozenset[int],
    *,
    skip_special_tokens: bool,
    max_new_tokens: int,
) -> tuple[str, str, int]:
    """Trim generated ids at the first EOS token, determine finish_reason, and decode cleanly."""
    stop_pos = next((idx for idx, token_id in enumerate(token_ids) if token_id in eos_ids), None)
    if stop_pos is not None:
        trimmed = token_ids[: stop_pos + 1]
        finish_reason = "stop"
    else:
        trimmed = token_ids
        finish_reason = "length" if len(token_ids) >= max_new_tokens else "stop"

    if skip_special_tokens:
        decoded = tokenizer.decode(trimmed, skip_special_tokens=True)
    else:
        drop_ids = eos_ids | ({int(tokenizer.pad_token_id)} if tokenizer.pad_token_id is not None else set())
        cleaned = [token_id for token_id in trimmed if token_id not in drop_ids]
        decoded = tokenizer.decode(cleaned, skip_special_tokens=False)
    return decoded, finish_reason, len(trimmed)


class TransformersAgentBackend:
    """In-process ``AutoModelForCausalLM`` multi-turn backend (bf16, sdpa) with no external inference server."""

    def __init__(self, model_name: str, batch_size: int, sampling: Sampling):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self.sampling = sampling
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(self.device)
        self.model.eval()
        self.eos_ids = _eos_token_ids(self.model, self.tokenizer)
        special_tokens = set(getattr(self.tokenizer, "all_special_tokens", ()) or ())
        self._skip_special_tokens = not bool(_PRESERVED_CONTROL_TAGS & special_tokens)
        self._wire_cache: dict[bool, bool] = {}

    def begin_seed(self, seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _uses_wire_form(self, tools: list[dict[str, Any]] | None) -> bool:
        key = tools is not None
        if key not in self._wire_cache:
            self._wire_cache[key] = _supports_wire_form_arguments(self.tokenizer, tools)
        return self._wire_cache[key]

    @torch.inference_mode()
    def generate_turns(
        self,
        conversations: list[list[dict[str, Any]]],
        tools: list[dict[str, Any]],
        seed: int,
        turn: int,
    ) -> list[TurnOutput]:
        """Generate one turn for each active conversation, length-sorted into batches of ``batch_size``."""
        del seed
        wire_form = self._uses_wire_form(tools)
        prompts = [
            self.tokenizer.apply_chat_template(
                _prepare_conversation(conv, wire_form_arguments=wire_form),
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
            )
            for conv in conversations
        ]
        opened_think = [text.rstrip().endswith("<think>") for text in prompts]
        order = sorted(range(len(prompts)), key=lambda idx: (len(prompts[idx]), idx))
        results: list[TurnOutput | None] = [None] * len(prompts)

        gen_kwargs: dict[str, Any] = {
            "pad_token_id": self.tokenizer.pad_token_id,
            "max_new_tokens": self.sampling.max_new_tokens,
            "do_sample": self.sampling.temperature > 0,
        }
        if self.sampling.temperature > 0:
            gen_kwargs["temperature"] = self.sampling.temperature
            gen_kwargs["top_p"] = self.sampling.top_p
            gen_kwargs["top_k"] = self.sampling.top_k

        for start in range(0, len(order), self.batch_size):
            chunk_indices = order[start : start + self.batch_size]
            chunk_texts = [prompts[idx] for idx in chunk_indices]
            # The chat template already wrote the special tokens.
            batch = self.tokenizer(chunk_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.device
            )
            output = self.model.generate(**batch, **gen_kwargs)
            new_tokens = output[:, batch["input_ids"].shape[1] :]
            for row_offset, orig_idx in enumerate(chunk_indices):
                row_ids = new_tokens[row_offset].tolist()
                decoded, finish_reason, n_toks = _trim_and_decode(
                    self.tokenizer,
                    row_ids,
                    self.eos_ids,
                    skip_special_tokens=self._skip_special_tokens,
                    max_new_tokens=self.sampling.max_new_tokens,
                )
                results[orig_idx] = parse_hermes_turn(
                    decoded,
                    finish_reason=finish_reason,
                    prompt_opened_think=opened_think[orig_idx],
                    completion_tokens=n_toks,
                    turn=turn,
                )

        return [item for item in results if item is not None]
