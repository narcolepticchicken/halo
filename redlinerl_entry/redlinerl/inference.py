"""Ministral-3-8B (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) loader and batched generator.

Compatible with SM80 (`A100-80GB`), SM90 (`H100`/`H200`), and SM100 (`B200`/`B300`) inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:
- Loads composite `Mistral3ForConditionalGeneration` via `AutoModelForImageTextToText` in BF16
  with `attn_implementation="sdpa"` (keeping the Pixtral vision tower and projector frozen while
  PEFT LoRA adapts all 34 `ministral3` language-model decoder layers).
- Uses the checkpoint's native Tekken `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]...</s>`
  chat template; because every `RedlineRL` conversation supplies an explicit `system` message,
  rendering is strictly deterministic across dates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_MINISTRAL3_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_MINISTRAL3_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"


def resolve_ministral3_stop_token_ids(tokenizer: Any) -> list[int]:
    """Return generation stop token IDs (`</s>` / `eos_token_id`)."""
    stop_ids: list[int] = []
    eos_tok_id = tokenizer.convert_tokens_to_ids("</s>")
    if isinstance(eos_tok_id, int) and eos_tok_id >= 0 and eos_tok_id != tokenizer.unk_token_id:
        stop_ids.append(eos_tok_id)

    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int) and raw_eos not in stop_ids:
        stop_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for tid in raw_eos:
            if isinstance(tid, int) and tid not in stop_ids:
                stop_ids.append(tid)
    return stop_ids


def load_ministral3_for_inference(
    model_name_or_path: str = DEFAULT_MINISTRAL3_MODEL,
    *,
    revision: str | None = DEFAULT_MINISTRAL3_REVISION,
    adapter_dir: str | None = None,
    attn_implementation: str = "sdpa",
    device: str = "cuda:0",
) -> tuple[Any, Any, list[int]]:
    """Load `Mistral3ForConditionalGeneration` (plus optional PEFT LoRA adapter) in BF16 on `device`."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for Ministral-3-8B inference, but torch.cuda.is_available() is False."
        )

    rev_kw: dict[str, Any] = {}
    if revision and not Path(model_name_or_path).exists():
        rev_kw["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **rev_kw)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            **rev_kw,
        )
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **rev_kw,
        )

    model = model.to(device)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
        model = model.to(device=device, dtype=torch.bfloat16)

    model.eval()
    stop_ids = resolve_ministral3_stop_token_ids(tokenizer)
    return model, tokenizer, stop_ids


def generate_ministral3_batch(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    conversations: list[list[dict[str, str]]],
    *,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run left-padded batched generation on Ministral-3-8B and decode assistant text."""
    import torch

    if not conversations:
        return []

    rendered_prompts = [
        tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
        )
        for conv in conversations
    ]
    has_bos_text = bool(tokenizer.bos_token and rendered_prompts[0].startswith(tokenizer.bos_token))
    encoded = tokenizer(
        rendered_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
        add_special_tokens=not has_bos_text,
    )
    device = next(model.parameters()).device
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_width = input_ids.shape[1]

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    do_sample = temperature > 1e-6
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": stop_ids,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )

    outputs: list[dict[str, Any]] = []
    stop_set = set(stop_ids)
    for row_idx in range(out_ids.shape[0]):
        new_token_ids = out_ids[row_idx, prompt_width:].tolist()
        trimmed_ids: list[int] = []
        for tid in new_token_ids:
            trimmed_ids.append(tid)
            if tid in stop_set:
                break
        content_ids = [tid for tid in trimmed_ids if tid not in stop_set and tid != tokenizer.pad_token_id]
        visible_text = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
        outputs.append(
            {
                "raw_completion": visible_text,
                "reasoning_content": "",
                "content": visible_text,
                "num_generated_tokens": len(trimmed_ids),
            }
        )
    return outputs
