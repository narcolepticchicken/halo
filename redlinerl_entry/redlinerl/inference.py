"""Muse-Glimmer-30B (`meta-models/Muse-Glimmer-30B`) loader and batched multi-channel generator.

Compatible with SM80 (`A100-80GB`), SM90 (`H100`/`H200`), and SM100 (`B200`/`B300`) inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:
- Loads dense `MuseGlimmerForConditionalGeneration` via `AutoModelForImageTextToText` in BF16
  with `attn_implementation="flash_attention_2"` (no DeepEP, no SM90/SM100-only FA3/FA4 required).
- Pins Halo's deterministic `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`.
- Stops generation on `<|eot|>` / `<|end_of_text|>` while NEVER stopping early on `<|eom|>`
  (which closes only the internal `to=self` reasoning segment).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from redlinerl.prompts import parse_muse_glimmer_completion

DEFAULT_MUSE_GLIMMER_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_MUSE_GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def resolve_muse_glimmer_jinja_path() -> Path:
    entry_root = Path(__file__).resolve().parent.parent
    candidates = (
        Path("/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
        entry_root.parent / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Could not locate jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    )


def resolve_muse_stop_token_ids(tokenizer: Any) -> list[int]:
    """Return generation stop token IDs (`<|eot|>`, `<|end_of_text|>`, `eos_token_id`) excluding `<|eom|>`."""
    eom_id = tokenizer.convert_tokens_to_ids("<|eom|>")
    stop_ids: list[int] = []

    for tok_name in ("<|eot|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid != eom_id:
            if tid not in stop_ids:
                stop_ids.append(tid)

    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int) and raw_eos != eom_id and raw_eos not in stop_ids:
        stop_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for tid in raw_eos:
            if isinstance(tid, int) and tid != eom_id and tid not in stop_ids:
                stop_ids.append(tid)

    if not stop_ids and isinstance(raw_eos, int):
        stop_ids.append(raw_eos)
    return stop_ids


def load_muse_glimmer_for_inference(
    model_name_or_path: str = DEFAULT_MUSE_GLIMMER_MODEL,
    *,
    revision: str | None = DEFAULT_MUSE_GLIMMER_REVISION,
    adapter_dir: str | None = None,
    attn_implementation: str = "sdpa",
    device: str = "cuda:0",
) -> tuple[Any, Any, list[int]]:
    """Load `MuseGlimmerForConditionalGeneration` (plus optional PEFT LoRA adapter) in BF16 on `device`."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for Muse-Glimmer-30B inference, but torch.cuda.is_available() is False."
        )

    rev_kw: dict[str, Any] = {}
    if revision and not Path(model_name_or_path).exists():
        rev_kw["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **rev_kw)
    tokenizer.chat_template = resolve_muse_glimmer_jinja_path().read_text(encoding="utf-8")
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
        # Fallback to SDPA if flash_attn is unavailable on an external host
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
    stop_ids = resolve_muse_stop_token_ids(tokenizer)
    return model, tokenizer, stop_ids


def generate_muse_glimmer_batch(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    conversations: list[list[dict[str, str]]],
    *,
    reasoning_effort: str = "low",
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_new_tokens: int = 1536,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run left-padded batched generation on Muse-Glimmer-30B and parse `to=self` + `to=user` channels."""
    import torch

    if not conversations:
        return []

    rendered_prompts = [
        tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        for conv in conversations
    ]
    # Note: Muse-Glimmer template already prepends `bos_token`, so tokenize with `add_special_tokens=False`
    # when BOS is already at index 0 to avoid duplicate BOS tokens.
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
    for row_idx in range(out_ids.shape[0]):
        new_token_ids = out_ids[row_idx, prompt_width:].tolist()
        # Trim trailing pad tokens after stop token
        trimmed_ids: list[int] = []
        for tid in new_token_ids:
            trimmed_ids.append(tid)
            if tid in stop_ids:
                break
        raw_text = tokenizer.decode(trimmed_ids, skip_special_tokens=False)
        reasoning_text, visible_text = parse_muse_glimmer_completion(raw_text)
        outputs.append(
            {
                "raw_completion": raw_text,
                "reasoning_content": reasoning_text,
                "content": visible_text,
                "num_generated_tokens": len(trimmed_ids),
            }
        )
    return outputs
