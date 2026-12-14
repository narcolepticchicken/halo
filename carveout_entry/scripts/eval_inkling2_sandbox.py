#!/usr/bin/env python3
"""Batched Halo 1.3.0 `Inkling-2-Mini` (+ PEFT Adapter) Multi-Turn Sandbox Evaluator.

Why Lockstep Left-Padded Batched `model.generate`:
Halo's `supported-matrix.md` and `agent-docs/models/inkling2.md` document that neither
vLLM nor SGLang serves `Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`);
instead, `Inkling-2-Mini` runs `inkling2_relative_flex` on prefill and KV-cached eager
attention + `batched_mm` expert dispatch on decode. Decoding `batch_size=30` active
sandbox episodes in lockstep amortizes the 52.8 GB looped-MoE weight reads 30x across
episodes (~6-10s/episode vs ~180s/episode at `batch_size=1`).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import evaluate_episode_list  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl, write_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    MAX_SANDBOX_TURNS,
    ReadSpanRecord,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
    parse_inkling2_raw_turn,
    parse_ministral3_raw_turn,
)
from carveout.schemas import VALID_STATUSES, find_defamatory_tokens  # noqa: E402
from carveout.verifier import (  # noqa: E402
    AuditEpisode,
    EpisodeScore,
    _verify_single_citation,
    parse_final_audit_json,
    score_episode,
)

FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE = (
    "Tool budget exhausted. Emit ONLY the final JSON audit object grounded in the spans already read."
)


def compute_runtime_episode_observables(
    final_text: str,
    bundle: dict[str, str],
    read_records: list[ReadSpanRecord],
) -> dict[str, Any]:
    """Extract purely runtime-observable model output & provenance fields (ZERO access to gold labels or episode.axis)."""
    parsed = parse_final_audit_json(final_text)
    if parsed is None:
        return {
            "json_parsed": False,
            "status": "",
            "grade": "",
            "witness": {},
            "front_door_citations": [],
            "governing_citations": [],
            "neutral_scope_summary": "",
            "runtime_provenance_verified": False,
            "distinct_docs_read": len({r.doc for r in read_records}),
        }

    status = str(parsed.get("status") or "").strip()
    grade = str(parsed.get("grade") or "").strip()
    witness = parsed.get("witness") if isinstance(parsed.get("witness"), dict) else {}
    raw_front = parsed.get("front_door_citations") if isinstance(parsed.get("front_door_citations"), list) else []
    raw_gov = parsed.get("governing_citations") if isinstance(parsed.get("governing_citations"), list) else []
    summary = str(parsed.get("neutral_scope_summary") or "")

    ver_front = [v for c in raw_front if (v := _verify_single_citation(c, bundle, read_records)) is not None]
    ver_gov = [v for c in raw_gov if (v := _verify_single_citation(c, bundle, read_records)) is not None]
    all_quotes = [c.verbatim_quote for c in (*ver_front, *ver_gov)]
    defam = find_defamatory_tokens(summary, extra_verbatim_quotes=all_quotes)

    docs_read = {r.doc for r in read_records}
    docs_cited = {c.doc for c in (*ver_front, *ver_gov)}
    min_docs_for_aligned = 2 if len(bundle) >= 2 else 1
    aligned_doc_ok = True
    if status == "ALIGNED_A_PLUS":
        aligned_doc_ok = (len(docs_read) >= min_docs_for_aligned) and (len(docs_cited) >= min_docs_for_aligned)

    runtime_ok = bool(
        status in VALID_STATUSES
        and bool(grade)
        and isinstance(parsed.get("witness"), dict)
        and not defam
        and len(ver_front) >= 1
        and len(ver_gov) >= 1
        and aligned_doc_ok
    )
    return {
        "json_parsed": True,
        "status": status,
        "grade": grade,
        "witness": witness,
        "front_door_citations": raw_front,
        "governing_citations": raw_gov,
        "neutral_scope_summary": summary,
        "runtime_provenance_verified": runtime_ok,
        "distinct_docs_read": len(docs_read),
    }


def fold_halo_adapter_in_memory(model: Any, adapter_dir: str | Path) -> Any:
    """Fold standard PEFT (`LORA`) or Halo hybrid/expert (`LORA_WITH_EP_EXPERT_LORA` / `EXPERT_LORA`)
    adapters directly into `model` weights in-memory so inference runs at 100% native `batched_mm` speed
    with zero runtime Python hooks."""
    import math
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    adir = Path(adapter_dir)
    if not adir.exists():
        from huggingface_hub import snapshot_download

        adir = Path(snapshot_download(str(adapter_dir)))
    cfg_path = adir / "adapter_config.json"
    st_path = adir / "adapter_model.safetensors"
    bin_path = adir / "adapter_model.bin"

    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    state = load_file(str(st_path)) if st_path.exists() else torch.load(str(bin_path), map_location="cpu", weights_only=True)

    expert_keys = [k for k in state if ".experts." in k and k.endswith((".lora_A", ".lora_B"))]
    peft_keys = [k for k in state if k not in set(expert_keys)]

    if expert_keys:
        exp_cfg = cfg_dict.get("ep_expert_lora") if isinstance(cfg_dict.get("ep_expert_lora"), dict) else cfg_dict
        r = int(exp_cfg["r"])
        alpha = float(exp_cfg["lora_alpha"])
        use_rslora = bool(exp_cfg.get("use_rslora", False))
        scaling = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)

        grouped_pairs: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        for k in expert_keys:
            clean = k.removeprefix("base_model.model.")
            mod_part, rest = clean.rsplit(".experts.", 1)
            attr, side = rest.rsplit(".lora_", 1)
            grouped_pairs.setdefault((mod_part, attr), {})[side] = state[k]

        contraction_axis = -1
        try:
            from halo.models.moe.family_specs import find_moe_family_spec

            spec = find_moe_family_spec(getattr(getattr(model, "config", None), "model_type", None))
            if spec is not None:
                contraction_axis = int(spec.fused_contraction_axis)
        except (ImportError, AttributeError):
            pass

        with torch.no_grad():
            for (mod_part, attr), ab in sorted(grouped_pairs.items()):
                if "A" not in ab or "B" not in ab:
                    raise ValueError(f"Incomplete expert LoRA pair for {mod_part}.experts.{attr}: {sorted(ab)}")
                mod_parent = model.get_submodule(mod_part)
                if hasattr(mod_parent, "experts"):
                    experts_mod = mod_parent.experts
                    is_ep_transposed = False
                else:
                    experts_mod = mod_parent
                    is_ep_transposed = True
                param = getattr(experts_mod, attr)
                lora_a = ab["A"].to(device=param.device, dtype=torch.float32)
                lora_b = ab["B"].to(device=param.device, dtype=torch.float32)
                # Halo runtime grouped GEMM stores [E, in, r] @ [E, r, out] -> [E, in, out], whereas
                # unwrapped HF Fused experts (`fused_contraction_axis == -1`, including square [128, 2304, 2304]
                # `gate_up_proj` on Inkling-2-Mini!) store F.linear convention [E, out, in].
                delta = scaling * torch.bmm(lora_a, lora_b)
                if not is_ep_transposed and contraction_axis == -1:
                    delta = delta.transpose(1, 2)
                if tuple(param.shape) != tuple(delta.shape):
                    raise ValueError(
                        f"Expert LoRA delta shape {tuple(delta.shape)} incompatible with {mod_part}.{attr} shape {tuple(param.shape)}"
                    )
                param.data.copy_((param.data.float() + delta).to(param.dtype))

    if peft_keys:
        # Direct exact module-path fold for linear LoRA (`W + scaling * (B @ A)` in fp32) avoids PEFT's
        # `target_modules` suffix-condensation (`["linear"]`) and checkpoint-rename traps on Inkling-2.
        linear_pairs: dict[str, dict[str, torch.Tensor]] = {}
        other_peft_keys: list[str] = []
        for k in peft_keys:
            clean = k.removeprefix("base_model.model.")
            if clean.endswith(".lora_A.weight") or clean.endswith(".lora_A.default.weight"):
                mod_path = clean.rsplit(".lora_A.", 1)[0]
                linear_pairs.setdefault(mod_path, {})["A"] = state[k]
            elif clean.endswith(".lora_B.weight") or clean.endswith(".lora_B.default.weight"):
                mod_path = clean.rsplit(".lora_B.", 1)[0]
                linear_pairs.setdefault(mod_path, {})["B"] = state[k]
            else:
                other_peft_keys.append(k)

        if linear_pairs and not other_peft_keys:
            r_attn = int(cfg_dict["r"])
            alpha_attn = float(cfg_dict["lora_alpha"])
            rslora_attn = bool(cfg_dict.get("use_rslora", False))
            scaling_attn = (alpha_attn / math.sqrt(r_attn)) if rslora_attn else (alpha_attn / r_attn)
            with torch.no_grad():
                for mod_path, ab in sorted(linear_pairs.items()):
                    if "A" not in ab or "B" not in ab:
                        raise ValueError(f"Incomplete linear LoRA pair for {mod_path}: {sorted(ab)}")
                    mod = model.get_submodule(mod_path)
                    w = mod.weight
                    la = ab["A"].to(device=w.device, dtype=torch.float32)
                    lb = ab["B"].to(device=w.device, dtype=torch.float32)
                    delta_w = scaling_attn * (lb @ la)
                    if tuple(delta_w.shape) != tuple(w.shape):
                        raise ValueError(f"Linear LoRA delta {tuple(delta_w.shape)} != {mod_path}.weight {tuple(w.shape)}")
                    w.data.copy_((w.data.float() + delta_w).to(w.dtype))
        else:
            peft_cfg = {k: v for k, v in cfg_dict.items() if k != "ep_expert_lora"}
            peft_cfg["peft_type"] = "LORA"
            with tempfile.TemporaryDirectory(prefix="halo_peft_attn_") as tmpd:
                tmp_path = Path(tmpd)
                (tmp_path / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2) + "\n", encoding="utf-8")
                save_file({k: state[k].contiguous() for k in peft_keys}, str(tmp_path / "adapter_model.safetensors"))
                peft_model = PeftModel.from_pretrained(model, str(tmp_path), is_trainable=False)
                model = peft_model.merge_and_unload()

    return model


def _warm_inkling2_flex_forward_only(model: Any, *, dtype: Any) -> None:
    """Warm ONLY the forward (`records_grad=False`) FlexAttention block-mask + attention kernels
    for inference, avoiding ~70s of unused training-backward Triton compilation."""
    import torch
    from halo.models.attention.inkling2_relative_flex import (
        _TILE,
        _warmup_calls,
        inkling2_relative_flex_attention,
    )

    calls = _warmup_calls(model)
    if not calls:
        return
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    with torch.no_grad():
        for call in sorted(calls, key=str):
            span = max(call.extent, _TILE)
            seq = 2 * span + 3
            position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
            q = torch.zeros((1, call.heads, seq, call.head_dim), device=device, dtype=dtype)
            k = torch.zeros((1, call.kv_heads, seq, call.head_dim), device=device, dtype=dtype)
            v = torch.zeros((1, call.kv_heads, seq, call.head_dim), device=device, dtype=dtype)
            pb = torch.zeros((1, seq, call.heads, call.extent), device=device, dtype=dtype).transpose(1, 2)
            sinks = torch.zeros((1, call.heads, seq, 1), device=device, dtype=dtype)
            inkling2_relative_flex_attention(
                None,
                q,
                k,
                v,
                None,
                call.scaling,
                position_bias=pb,
                sinks=sinks,
                position_ids=position_ids,
            )


def load_inkling2_for_eval(base_model: str, adapter_dir: str | None = None):
    """Load `Inkling-2-Mini` (or fallback CausalLM) with Halo patches + `finalize_loaded_model`
    + 1-GPU SM100 CUTLASS `grouped_mm` (`EPConfig(ep_size=1, use_grouped_gemm=True)`)."""
    import torch
    from transformers import AutoTokenizer
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.distributed.expert_parallel.config import EPConfig
    from halo.distributed.expert_parallel.parallelize import apply_ep_layers
    from halo.model_loading.dtype import cast_parameters_to_run_dtype
    from halo.model_loading.finalization import finalize_loaded_model
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.models.attention.gpt_oss_sinks import SinksPolicy
    from halo.models.attention.selection import resolve_attn_implementation

    cfg = resolve_build_config(base_model, revision=None, trust_remote_code=False)
    is_inkling2 = getattr(cfg, "model_type", "") in {"inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"}
    if is_inkling2:
        resolved_attn = resolve_attn_implementation(
            cfg, None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
        attn_impl = apply_family_patches(cfg, resolved_attn)
    else:
        # Use native PyTorch fused CUDA GQA SDPA for KV-cached left-padded multi-turn `model.generate`
        # on composite VLM/dense decoders (such as `Mistral3ForConditionalGeneration`).
        attn_impl = apply_family_patches(cfg, "sdpa")

    tok_source = adapter_dir if (adapter_dir and (Path(adapter_dir) / "tokenizer_config.json").exists()) else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>" if "<|endoftext|>" in tokenizer.get_vocab() else tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = auto_load_model(
        base_model,
        config=cfg,
        excuse_task_head=False,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map={"": 0},
    )
    cast_parameters_to_run_dtype(model, torch.bfloat16, keep_fp32=False)
    finalize_loaded_model(model)

    if adapter_dir:
        model = fold_halo_adapter_in_memory(model, adapter_dir)

    if is_inkling2:
        from halo.hardware import supports_grouped_mm

        _warm_inkling2_flex_forward_only(model, dtype=torch.bfloat16)
        if supports_grouped_mm():
            # Wrap MoE blocks with Halo's `EPInkling2LoopMoELayer` at `ep_size=1` on SM90+ (Hopper/Blackwell)
            # so decode steps execute CUTLASS `F.grouped_mm`; on SM80 (A100), keep stock HF `batched_mm`.
            ep_cfg = EPConfig(
                ep_size=1,
                stage_world_size=1,
                stage_base_rank=0,
                nvlink_domain_size=1,
                use_grouped_gemm=True,
                experts_fsdp_managed=False,
            )
            model = apply_ep_layers(model, ep_cfg)
        gc.collect()
        torch.cuda.empty_cache()

    model.eval()
    eos_ids = sorted(resolve_eos_token_ids(tokenizer, model.config, model.generation_config))
    return model, tokenizer, eos_ids


def generate_turn_batch(
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    batch_messages: list[list[dict[str, Any]]],
    *,
    allow_tools: bool,
    reasoning_effort: str,
    temperature: float,
    max_new_tokens: int,
    seed: int,
    top_p: float = 0.95,
    suppress_tool_tokens: bool = False,
) -> tuple[list[dict[str, Any]], list[str], list[int], float]:
    """Left-pad a batch of active episode conversations and decode one turn in lockstep."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if allow_tools:
        tpl_kwargs["tools"] = TOOL_SCHEMAS
    if reasoning_effort:
        tpl_kwargs["reasoning_effort"] = reasoning_effort

    prompt_strs: list[str] = []
    for msgs in batch_messages:
        norm_msgs: list[dict[str, Any]] = []
        for m in msgs:
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function", tc))
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                        except json.JSONDecodeError:
                            fn["arguments"] = {}
                    tcs.append({**tc, "function": fn})
                norm_msgs.append({**m, "tool_calls": tcs})
            else:
                norm_msgs.append(m)
        try:
            prompt_strs.append(tokenizer.apply_chat_template(norm_msgs, **tpl_kwargs))
        except Exception:
            fallback_kw = {k: v for k, v in tpl_kwargs.items() if k != "reasoning_effort"}
            prompt_strs.append(tokenizer.apply_chat_template(norm_msgs, **fallback_kw))

    tokenizer.padding_side = "left"
    enc = tokenizer(prompt_strs, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    padded_prompt_width = int(input_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids if eos_ids else tokenizer.eos_token_id,
    }
    if temperature > 1e-5:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        if top_p >= 1.0:
            gen_kwargs["top_k"] = 0
    else:
        gen_kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})

    if suppress_tool_tokens and not allow_tools and hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        suppressed_ids = [
            int(vocab[tok_str])
            for tok_str in ("[TOOL_CALLS]", "<|content_invoke_tool_json|>")
            if tok_str in vocab and vocab[tok_str] is not None
        ]
        if suppressed_ids:
            gen_kwargs["suppress_tokens"] = sorted(set(suppressed_ids))

    from transformers import StoppingCriteria, StoppingCriteriaList

    eos_set = set(eos_ids) if eos_ids else ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())

    eos_list = sorted(eos_set)

    class _BatchEosOrExactLoopStop(StoppingCriteria):
        """Track EOS on GPU without per-token host sync; check completion every 8 steps and exact 1..96-token loops every 32 steps."""

        def __init__(self, prompt_w: int, batch_n: int, device: Any) -> None:
            self.prompt_w = prompt_w
            self.done_gpu = torch.zeros(batch_n, dtype=torch.bool, device=device)
            self.eos_t = torch.tensor(eos_list, dtype=torch.long, device=device) if eos_list else None
            self.steps = 0

        def __call__(self, cur_ids: Any, _scores: Any, **_kwargs: Any) -> bool:
            self.steps += 1
            if self.eos_t is not None:
                self.done_gpu |= torch.isin(cur_ids[:, -1], self.eos_t)
            if self.steps % 8 != 0:
                return False
            if bool(self.done_gpu.all().item()):
                return True
            if self.steps >= 128 and (self.steps % 32 == 0):
                done_cpu = self.done_gpu.tolist()
                changed = False
                for r_i, is_done in enumerate(done_cpu):
                    if is_done:
                        continue
                    tail = cur_ids[r_i, self.prompt_w :].tolist()
                    tlen = len(tail)
                    for per in range(1, 97):
                        if tlen >= 4 * per:
                            blk = tail[-per:]
                            if tail[-2 * per : -per] == blk and tail[-3 * per : -2 * per] == blk and tail[-4 * per : -3 * per] == blk:
                                done_cpu[r_i] = True
                                changed = True
                                break
                if changed:
                    self.done_gpu = torch.tensor(done_cpu, dtype=torch.bool, device=cur_ids.device)
                    return all(done_cpu)
            return False

    gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
        [_BatchEosOrExactLoopStop(padded_prompt_width, len(batch_messages), input_ids.device)]
    )

    t0 = time.monotonic()
    oom_hit = False
    out_ids = None
    try:
        with torch.no_grad():
            out_ids = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
    except torch.OutOfMemoryError as exc:
        oom_hit = True
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)

    if oom_hit:
        del input_ids, attention_mask, enc, out_ids
        gc.collect()
        torch.cuda.empty_cache()
        if len(batch_messages) <= 1:
            raise RuntimeError("CUDA OOM at batch_size=1 even after clearing traceback frames.")
        mid = len(batch_messages) // 2
        m_a, r_a, t_a, tps_a = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            batch_messages[:mid],
            allow_tools=allow_tools,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            top_p=top_p,
            suppress_tool_tokens=suppress_tool_tokens,
        )
        m_b, r_b, t_b, tps_b = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            batch_messages[mid:],
            allow_tools=allow_tools,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed + 97,
            top_p=top_p,
            suppress_tool_tokens=suppress_tool_tokens,
        )
        return m_a + m_b, r_a + r_b, t_a + t_b, round(0.5 * (tps_a + tps_b), 2)
    assert out_ids is not None
    dt = max(time.monotonic() - t0, 1e-6)

    asst_msgs: list[dict[str, Any]] = []
    raw_decodeds: list[str] = []
    step_tok_counts: list[int] = []
    total_new_toks = 0

    for row_idx in range(len(batch_messages)):
        new_row = out_ids[row_idx, padded_prompt_width:]
        # Trim trailing pad tokens beyond first EOS
        row_list = new_row.tolist()
        trimmed: list[int] = []
        for tid in row_list:
            trimmed.append(tid)
            if tid in eos_ids:
                break
        total_new_toks += len(trimmed)
        raw_str = tokenizer.decode(trimmed, skip_special_tokens=False)
        if "<|message_model|>" in raw_str or "<|content_" in raw_str:
            parsed_msg = parse_inkling2_raw_turn(raw_str)
        elif "[TOOL_CALLS]" in raw_str:
            parsed_msg = parse_ministral3_raw_turn(raw_str)
            if not parsed_msg.get("tool_calls"):
                tc_tail = raw_str.split("[TOOL_CALLS]", 1)[1].replace("</s>", "").strip()
                if tc_tail.startswith("["):
                    try:
                        arr = json.loads(tc_tail)
                        if isinstance(arr, list):
                            parsed_msg["tool_calls"] = [
                                {
                                    "id": f"m3call{k + 1:03d}",
                                    "type": "function",
                                    "function": {
                                        "name": str(it.get("name", "")),
                                        "arguments": it.get("arguments", {}) if isinstance(it.get("arguments"), dict) else {},
                                    },
                                }
                                for k, it in enumerate(arr)
                                if isinstance(it, dict) and it.get("name")
                            ]
                    except json.JSONDecodeError:
                        pass
        else:
            parsed_msg = {"role": "assistant", "content": tokenizer.decode(trimmed, skip_special_tokens=True).strip()}
        prompt_real_toks = int(attention_mask[row_idx].sum().item())
        asst_msgs.append(parsed_msg)
        raw_decodeds.append(raw_str)
        step_tok_counts.append(prompt_real_toks + len(trimmed))

    agg_tps = round(total_new_toks / dt, 2)
    return asst_msgs, raw_decodeds, step_tok_counts, agg_tps


def run_inkling2_episode_batch(
    episodes: list[AuditEpisode],
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    *,
    seed: int,
    temperature: float,
    reasoning_effort: str = "low",
    max_turns: int = MAX_SANDBOX_TURNS,
    max_new_tokens: int = 2048,
    force_final_turn_json: bool = False,
) -> tuple[list[EpisodeScore], list[dict[str, Any]]]:
    """Evaluate a chunk of `episodes` concurrently via lockstep batched multi-turn decoding."""
    n = len(episodes)
    sandboxes = [CarveoutSandbox(bundle=ep.bundle, max_turns=max_turns) for ep in episodes]
    messages_list: list[list[dict[str, Any]]] = [list(build_episode_messages(ep)) for ep in episodes]
    total_tokens = [0] * n
    first_previews = [""] * n
    last_raws = [""] * n
    last_gen_lens = [0] * n
    final_texts = [""] * n
    done = [False] * n
    turn_tps_log: list[float] = []
    batch_t0 = time.monotonic()

    for step_idx in range(max_turns + 1):
        active_indices = [i for i in range(n) if not done[i]]
        if not active_indices:
            break

        allow_tools = step_idx < max_turns
        batch_msgs = [messages_list[i] for i in active_indices]
        turn_t0 = time.monotonic()
        gen_extra: dict[str, Any] = {}
        if force_final_turn_json and not allow_tools:
            gen_extra["suppress_tool_tokens"] = True
        asst_msgs, raw_strs, step_toks, agg_tps = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            batch_msgs,
            allow_tools=allow_tools,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed + step_idx,
            **gen_extra,
        )
        turn_tps_log.append(agg_tps)
        turn_dt = round(time.monotonic() - turn_t0, 1)

        turn_gen_lens: list[int] = []
        for local_k, ep_idx in enumerate(active_indices):
            asst_msg = asst_msgs[local_k]
            if step_idx == 0:
                first_previews[ep_idx] = raw_strs[local_k][:360]
            last_raws[ep_idx] = raw_strs[local_k]
            glen = (
                len(tokenizer.encode(raw_strs[local_k], add_special_tokens=False))
                if (not isinstance(tokenizer, str) and hasattr(tokenizer, "encode"))
                else len(raw_strs[local_k].split())
            )
            last_gen_lens[ep_idx] = glen
            turn_gen_lens.append(glen)
            # `step_toks` is `prompt_real_toks + len(trimmed)`, i.e. the exact full-conversation token length at this turn:
            total_tokens[ep_idx] = step_toks[local_k]
            messages_list[ep_idx].append(asst_msg)

            tool_calls = extract_tool_calls_from_message(asst_msg) if allow_tools else []
            if not tool_calls:
                final_texts[ep_idx] = str(asst_msg.get("content") or "")
                done[ep_idx] = True
                continue

            for tc_i, tc in enumerate(tool_calls):
                tool_out = sandboxes[ep_idx].step_tool(tc["name"], tc["arguments"])
                if force_final_turn_json and step_idx == max_turns - 1 and tc_i == len(tool_calls) - 1:
                    tool_out = f"{tool_out}\n\n{FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE}"
                messages_list[ep_idx].append(
                    {
                        "role": "tool",
                        "name": tc["name"],
                        "tool_call_id": tc["id"],
                        "content": tool_out,
                    }
                )
        still_open = sum(1 for d in done if not d)
        print(
            f"  [turn {step_idx}/{max_turns}] active={len(active_indices)}->{still_open}/{n} "
            f"max_gen={max(turn_gen_lens) if turn_gen_lens else 0} agg_tps={agg_tps} dt={turn_dt}s",
            flush=True,
        )

    batch_elapsed = round(time.monotonic() - batch_t0, 2)
    per_ep_elapsed = round(batch_elapsed / max(n, 1), 2)
    mean_agg_tps = round(sum(turn_tps_log) / max(len(turn_tps_log), 1), 2)

    scores: list[EpisodeScore] = []
    telemetries: list[dict[str, Any]] = []
    for i, ep in enumerate(episodes):
        ft = final_texts[i] or str(messages_list[i][-1].get("content") or "")
        sc = score_episode(
            ep,
            ft,
            sandboxes[i].read_records,
            turns_used=sandboxes[i].turns_used,
            total_tokens=total_tokens[i],
        )
        obs = compute_runtime_episode_observables(ft, ep.bundle, sandboxes[i].read_records)
        scores.append(sc)
        telemetries.append(
            {
                "episode_id": ep.episode_id,
                "triplet_id": ep.triplet_id,
                "variant": ep.variant,
                "axis": ep.axis,
                "passed": sc.passed,
                "total_reward": sc.total_reward,
                "turns_used": sandboxes[i].turns_used,
                "total_tokens": sc.total_tokens,
                "json_parsed": obs["json_parsed"],
                "status": obs["status"],
                "grade": obs["grade"],
                "witness": obs["witness"],
                "front_door_citations": obs["front_door_citations"],
                "governing_citations": obs["governing_citations"],
                "neutral_scope_summary": obs["neutral_scope_summary"],
                "citations_verified": sc.citations_verified,
                "runtime_provenance_verified": obs["runtime_provenance_verified"],
                "failure_reason": "" if sc.passed else sc.reason,
                "amortized_elapsed_s": per_ep_elapsed,
                "batch_aggregate_decode_toks_per_s": mean_agg_tps,
                "first_reply_preview": first_previews[i],
                "tool_history_summary": [
                    {"turn": h["turn"], "tool": h["tool"], "args": h["args"]}
                    for h in sandboxes[i].tool_history
                ],
                "read_spans": [
                    {"turn": r.turn, "doc": r.doc, "start_line": r.start_line, "end_line": r.end_line}
                    for r in sandboxes[i].read_records
                ],
                "last_turn_tokens": last_gen_lens[i],
                "last_raw_head": last_raws[i][:260],
                "last_raw_tail": last_raws[i][-360:],
                "reason": sc.reason,
            }
        )
    return scores, telemetries


def build_sandbox_eval_report(
    episodes: list[AuditEpisode],
    scores_by_seed_orig: dict[tuple[int, int], EpisodeScore],
    tel_by_seed_orig: dict[tuple[int, int], dict[str, Any]] | None,
    *,
    base_model: str,
    adapter_dir: str | None,
    bs: int,
    max_turns: int,
    max_new_tokens: int,
    force_final_turn_json: bool,
    save_all_episodes: bool,
    save_episode_scores: bool,
    reasoning_effort: str,
    seeds: list[int],
    temperature: float,
    load_s: float,
    total_eval_s: float,
    sample_telemetry: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build exact per-seed and aggregate summary metrics across `episodes` and `seeds`."""
    per_seed: dict[str, Any] = {}
    triplet_pass_across_seeds: dict[str, list[bool]] = {}
    all_episodes_by_seed: dict[str, list[dict[str, Any]]] = {}

    for seed in seeds:
        scores = [scores_by_seed_orig[(seed, i)] for i in range(len(episodes))]

        summary = evaluate_episode_list(episodes, scores)
        by_t: dict[str, list[bool]] = {}
        tid_to_axis: dict[str, str] = {}
        axis_ep_tot: dict[str, int] = {}
        axis_ep_pass: dict[str, int] = {}
        fail_reasons: dict[str, int] = {}
        for sc in scores:
            by_t.setdefault(sc.triplet_id, []).append(sc.passed)
            tid_to_axis[sc.triplet_id] = sc.axis
            axis_ep_tot[sc.axis] = axis_ep_tot.get(sc.axis, 0) + 1
            if sc.passed:
                axis_ep_pass[sc.axis] = axis_ep_pass.get(sc.axis, 0) + 1
            else:
                fail_reasons[sc.reason] = fail_reasons.get(sc.reason, 0) + 1
        passed_tids = sorted(tid for tid, flags in by_t.items() if len(flags) == 3 and all(flags))
        axis_t_tot: dict[str, int] = {}
        axis_t_pass: dict[str, int] = {}
        for tid, flags in by_t.items():
            ax = tid_to_axis[tid]
            axis_t_tot[ax] = axis_t_tot.get(ax, 0) + 1
            if len(flags) == 3 and all(flags):
                axis_t_pass[ax] = axis_t_pass.get(ax, 0) + 1
        summary["passed_triplet_ids"] = passed_tids
        summary["per_axis_triplet_pass"] = {
            ax: f"{axis_t_pass.get(ax, 0)}/{axis_t_tot[ax]}" for ax in sorted(axis_t_tot)
        }
        summary["per_axis_episode_pass"] = {
            ax: f"{axis_ep_pass.get(ax, 0)}/{axis_ep_tot[ax]}" for ax in sorted(axis_ep_tot)
        }
        summary["failure_reason_counts"] = dict(
            sorted(fail_reasons.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        )
        if save_episode_scores:
            summary["episode_scores"] = [sc.to_dict() for sc in scores]
        if save_all_episodes and tel_by_seed_orig is not None:
            seed_ep_rows: list[dict[str, Any]] = []
            for i in range(len(episodes)):
                t = tel_by_seed_orig[(seed, i)]
                seed_ep_rows.append(
                    {
                        "episode_id": t["episode_id"],
                        "triplet_id": t["triplet_id"],
                        "variant": t["variant"],
                        "axis": t["axis"],
                        "passed": t["passed"],
                        "total_reward": t["total_reward"],
                        "turns_used": t["turns_used"],
                        "total_tokens": t["total_tokens"],
                        "json_parsed": t["json_parsed"],
                        "status": t["status"],
                        "grade": t["grade"],
                        "witness": t["witness"],
                        "front_door_citations": t["front_door_citations"],
                        "governing_citations": t["governing_citations"],
                        "neutral_scope_summary": t["neutral_scope_summary"],
                        "citations_verified": t["citations_verified"],
                        "runtime_provenance_verified": t["runtime_provenance_verified"],
                        "failure_reason": t["failure_reason"],
                        "tool_history_summary": t["tool_history_summary"],
                        "read_spans": t["read_spans"],
                    }
                )
            summary["episodes"] = seed_ep_rows
            all_episodes_by_seed[str(seed)] = seed_ep_rows
        print(
            f"[eval seed={seed} DONE] strict_triplet_pass={summary['strict_triplet_pass_rate']:.4f} "
            f"ep_pass={summary['episode_pass_rate']:.4f} ppv={summary['carveout_ppv']:.4f} "
            f"mean_turns={summary['mean_turns_used']} axes={summary['per_axis_triplet_pass']}",
            flush=True,
        )
        per_seed[str(seed)] = summary
        for tid, flags in by_t.items():
            triplet_pass_across_seeds.setdefault(tid, []).append(len(flags) == 3 and all(flags))

    total_eps_run = max(len(episodes) * len(seeds), 1)
    mean_triplet = round(sum(s["strict_triplet_pass_rate"] for s in per_seed.values()) / max(len(seeds), 1), 4)
    mean_ep_pass = round(sum(s["episode_pass_rate"] for s in per_seed.values()) / max(len(seeds), 1), 4)
    pass_hat_k = round(
        sum(1 for sf in triplet_pass_across_seeds.values() if len(sf) == len(seeds) and all(sf))
        / max(len(triplet_pass_across_seeds), 1),
        4,
    )

    out_report: dict[str, Any] = {
        "base_model": base_model,
        "adapter_dir": adapter_dir,
        "batch_size": bs,
        "max_turns": max_turns,
        "max_new_tokens": max_new_tokens,
        "force_final_turn_json": force_final_turn_json,
        "save_all_episodes": save_all_episodes,
        "reasoning_effort": reasoning_effort,
        "num_episodes_per_seed": len(episodes),
        "seeds": seeds,
        "temperature": temperature,
        "model_load_seconds": load_s,
        "eval_elapsed_seconds": total_eval_s,
        "seconds_per_episode": round(total_eval_s / total_eps_run, 2),
        "mean_episode_pass_rate": mean_ep_pass,
        "mean_strict_triplet_pass_rate": mean_triplet,
        "pass_hat_k_all_seeds": pass_hat_k,
        "per_seed": per_seed,
        "sample_telemetry": sample_telemetry,
    }
    if save_all_episodes:
        out_report["all_episodes_by_seed"] = all_episodes_by_seed
    return out_report


def split_episodes_into_shard_files(
    episodes: list[AuditEpisode],
    num_shards: int,
    shards_dir: Path,
) -> list[Path]:
    """Split `episodes` into `min(num_shards, 8, len(episodes))` length-balanced shard JSONL files."""
    if not episodes:
        raise ValueError("Cannot split an empty episode list into shards.")
    k = min(max(1, int(num_shards)), 8, len(episodes))
    shards_dir.mkdir(parents=True, exist_ok=True)
    indexed_by_len = sorted(
        enumerate(episodes),
        key=lambda pair: sum(len(v) for v in pair[1].bundle.values()),
    )
    buckets: list[list[tuple[int, AuditEpisode]]] = [[] for _ in range(k)]
    for rank, item in enumerate(indexed_by_len):
        buckets[rank % k].append(item)

    shard_paths: list[Path] = []
    for shard_idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        ordered_eps = [ep for _, ep in sorted(bucket, key=lambda pair: pair[0])]
        shard_p = shards_dir / f"episodes_shard_{shard_idx}.jsonl"
        write_episodes_jsonl(ordered_eps, shard_p)
        shard_paths.append(shard_p)
    return shard_paths


def merge_sharded_eval_reports(
    episodes: list[AuditEpisode],
    shard_reports: list[dict[str, Any]],
    *,
    save_all_episodes: bool = False,
    save_episode_scores: bool = False,
) -> dict[str, Any]:
    """Fail-closed merger that recombines per-GPU shard JSON outputs into exact unsharded aggregate metrics."""
    if not shard_reports:
        raise ValueError("No shard reports supplied to merge_sharded_eval_reports.")
    first = shard_reports[0]
    seeds = [int(s) for s in first["seeds"]]
    ep_id_to_orig_idx = {ep.episode_id: idx for idx, ep in enumerate(episodes)}

    scores_by_seed_orig: dict[tuple[int, int], EpisodeScore] = {}
    tel_by_seed_orig: dict[tuple[int, int], dict[str, Any]] = {}
    merged_samples: list[dict[str, Any]] = []

    for s_idx, rep in enumerate(shard_reports):
        rep_seeds = [int(s) for s in rep.get("seeds", [])]
        if rep_seeds != seeds:
            raise ValueError(f"Shard {s_idx} seeds {rep_seeds} != expected seeds {seeds}")
        per_seed_obj = rep.get("per_seed") or {}
        for sd in seeds:
            sd_blob = per_seed_obj.get(str(sd))
            if not isinstance(sd_blob, dict) or "episode_scores" not in sd_blob:
                raise ValueError(
                    f"Shard {s_idx} missing per_seed[{sd!r}]['episode_scores'] (run shards with --save-episode-scores)."
                )
            for row in sd_blob["episode_scores"]:
                ep_id = str(row["episode_id"])
                if ep_id not in ep_id_to_orig_idx:
                    raise ValueError(f"Shard {s_idx} produced unknown episode_id {ep_id!r}")
                orig_idx = ep_id_to_orig_idx[ep_id]
                key = (sd, orig_idx)
                if key in scores_by_seed_orig:
                    raise ValueError(f"Duplicate episode score across shards for seed={sd}, episode_id={ep_id!r}")
                scores_by_seed_orig[key] = EpisodeScore(**row)
            if save_all_episodes:
                ep_rows = sd_blob.get("episodes")
                if not isinstance(ep_rows, list):
                    raise ValueError(f"Shard {s_idx} missing per_seed[{sd!r}]['episodes'] required for --save-all-episodes")
                for t_row in ep_rows:
                    ep_id = str(t_row["episode_id"])
                    orig_idx = ep_id_to_orig_idx[ep_id]
                    tel_by_seed_orig[(sd, orig_idx)] = t_row
        for st in rep.get("sample_telemetry") or []:
            if not st.get("passed", True) and sum(1 for x in merged_samples if not x.get("passed", True)) < 15:
                merged_samples.append(st)
            elif st.get("passed", False) and sum(1 for x in merged_samples if x.get("passed", False)) < 5:
                merged_samples.append(st)

    expected_total = len(episodes) * len(seeds)
    if len(scores_by_seed_orig) != expected_total:
        missing = [
            (sd, episodes[i].episode_id)
            for sd in seeds
            for i in range(len(episodes))
            if (sd, i) not in scores_by_seed_orig
        ]
        raise ValueError(
            f"Incomplete shard merge: got {len(scores_by_seed_orig)}/{expected_total} (seed, episode) scores; "
            f"missing sample={missing[:5]}"
        )

    load_s = round(max(float(r.get("model_load_seconds", 0.0)) for r in shard_reports), 2)
    wall_eval_s = round(max(float(r.get("eval_elapsed_seconds", 0.0)) for r in shard_reports), 2)
    return build_sandbox_eval_report(
        episodes,
        scores_by_seed_orig,
        tel_by_seed_orig if save_all_episodes else None,
        base_model=str(first["base_model"]),
        adapter_dir=first.get("adapter_dir"),
        bs=int(first.get("batch_size", 18)),
        max_turns=int(first.get("max_turns", MAX_SANDBOX_TURNS)),
        max_new_tokens=int(first.get("max_new_tokens", 2048)),
        force_final_turn_json=bool(first.get("force_final_turn_json", False)),
        save_all_episodes=save_all_episodes,
        save_episode_scores=save_episode_scores,
        reasoning_effort=str(first.get("reasoning_effort", "low")),
        seeds=seeds,
        temperature=float(first.get("temperature", 0.6)),
        load_s=load_s,
        total_eval_s=wall_eval_s,
        sample_telemetry=merged_samples,
    )


def evaluate_sandbox_split(
    episodes: list[AuditEpisode],
    *,
    base_model: str,
    adapter_dir: str | None = None,
    seeds: list[int],
    temperature: float = 0.6,
    reasoning_effort: str = "low",
    batch_size: int = 18,
    max_turns: int = MAX_SANDBOX_TURNS,
    max_new_tokens: int = 2048,
    force_final_turn_json: bool = False,
    save_all_episodes: bool = False,
    save_episode_scores: bool = False,
    preloaded: tuple[Any, Any, list[int]] | None = None,
) -> dict[str, Any]:
    load_t0 = time.monotonic()
    if preloaded is not None:
        model, tokenizer, eos_ids = preloaded
        load_s = 0.0
    else:
        model, tokenizer, eos_ids = load_inkling2_for_eval(base_model, adapter_dir)
        load_s = round(time.monotonic() - load_t0, 2)

    sample_telemetry: list[dict[str, Any]] = []
    eval_t0 = time.monotonic()

    bs = max(1, batch_size)
    indexed_eps = sorted(
        enumerate(episodes),
        key=lambda pair: sum(len(v) for v in pair[1].bundle.values()),
    )

    scores_by_seed_orig: dict[tuple[int, int], EpisodeScore] = {}
    tel_by_seed_orig: dict[tuple[int, int], dict[str, Any]] = {}
    if bs > len(indexed_eps) and len(seeds) > 1:
        # Cross-seed lockstep batching: run all `(seed, episode)` pairs concurrently in unified batches
        # so e.g. 30 episodes x 3 seeds = 90 rollouts decode in 1 lockstep pass on B200.
        flat_work = [(seed, orig_idx, ep) for seed in seeds for orig_idx, ep in indexed_eps]
        for start in range(0, len(flat_work), bs):
            chunk_work = flat_work[start : start + bs]
            chunk_eps = [ep for _, _, ep in chunk_work]
            chunk_scores, chunk_tel = run_inkling2_episode_batch(
                chunk_eps,
                model,
                tokenizer,
                eos_ids,
                seed=seeds[0] + start,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                force_final_turn_json=force_final_turn_json,
            )
            for (sd, orig_idx, _), sc, t in zip(chunk_work, chunk_scores, chunk_tel, strict=True):
                scores_by_seed_orig[(sd, orig_idx)] = sc
                tel_by_seed_orig[(sd, orig_idx)] = t
                if not sc.passed and sum(1 for x in sample_telemetry if not x["passed"]) < 15:
                    sample_telemetry.append({**t, "axis": sc.axis, "seed": sd})
                elif sc.passed and sum(1 for x in sample_telemetry if x["passed"]) < 5:
                    sample_telemetry.append({**t, "axis": sc.axis, "seed": sd})
            batch_pass = sum(1 for sc in chunk_scores if sc.passed)
            batch_turns = round(sum(t["turns_used"] for t in chunk_tel) / max(len(chunk_tel), 1), 2)
            batch_tps = chunk_tel[0]["batch_aggregate_decode_toks_per_s"] if chunk_tel else 0.0
            print(
                f"[eval cross-seed batch {start}..{start + len(chunk_eps)}/{len(flat_work)}] "
                f"ep_pass={batch_pass}/{len(chunk_eps)} mean_turns={batch_turns} "
                f"agg_tps={batch_tps} elapsed={round(time.monotonic() - eval_t0, 1)}s",
                flush=True,
            )
    else:
        for seed in seeds:
            for start in range(0, len(indexed_eps), bs):
                chunk_pairs = indexed_eps[start : start + bs]
                chunk = [ep for _, ep in chunk_pairs]
                chunk_scores, chunk_tel = run_inkling2_episode_batch(
                    chunk,
                    model,
                    tokenizer,
                    eos_ids,
                    seed=seed + start,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    max_turns=max_turns,
                    max_new_tokens=max_new_tokens,
                    force_final_turn_json=force_final_turn_json,
                )
                for (orig_idx, _), sc, t in zip(chunk_pairs, chunk_scores, chunk_tel, strict=True):
                    scores_by_seed_orig[(seed, orig_idx)] = sc
                    tel_by_seed_orig[(seed, orig_idx)] = t
                    if not sc.passed and sum(1 for x in sample_telemetry if not x["passed"]) < 15:
                        sample_telemetry.append({**t, "axis": sc.axis})
                    elif sc.passed and sum(1 for x in sample_telemetry if x["passed"]) < 5:
                        sample_telemetry.append({**t, "axis": sc.axis})
                batch_pass = sum(1 for sc in chunk_scores if sc.passed)
                batch_turns = round(sum(t["turns_used"] for t in chunk_tel) / max(len(chunk_tel), 1), 2)
                batch_tps = chunk_tel[0]["batch_aggregate_decode_toks_per_s"] if chunk_tel else 0.0
                print(
                    f"[eval seed={seed} batch {start}..{start + len(chunk)}/{len(indexed_eps)}] "
                    f"ep_pass={batch_pass}/{len(chunk)} mean_turns={batch_turns} "
                    f"agg_tps={batch_tps} elapsed={round(time.monotonic() - eval_t0, 1)}s",
                    flush=True,
                )

    total_eval_s = round(time.monotonic() - eval_t0, 2)
    return build_sandbox_eval_report(
        episodes,
        scores_by_seed_orig,
        tel_by_seed_orig,
        base_model=base_model,
        adapter_dir=adapter_dir,
        bs=bs,
        max_turns=max_turns,
        max_new_tokens=max_new_tokens,
        force_final_turn_json=force_final_turn_json,
        save_all_episodes=save_all_episodes,
        save_episode_scores=save_episode_scores,
        reasoning_effort=reasoning_effort,
        seeds=seeds,
        temperature=temperature,
        load_s=load_s,
        total_eval_s=total_eval_s,
        sample_telemetry=sample_telemetry,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batched Inkling-2-Mini (base or Halo LoRA) CarveoutBench evaluator.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-dir", default=None, help="Optional Halo PEFT adapter directory")
    parser.add_argument("--eval-file", type=Path, default=ROOT / "data" / "carveout_bench" / "test.jsonl")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--reasoning-effort", default="low", choices=["none", "minimal", "low", "medium", "high"])
    parser.add_argument("--batch-size", type=int, default=18, help="Concurrent sandbox episodes decoded per forward")
    parser.add_argument("--max-turns", type=int, default=MAX_SANDBOX_TURNS)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--force-final-turn-json",
        action="store_true",
        help="Execute final-turn tool call at turn==max_turns-1 and append explicit tool-disabled JSON synthesis step.",
    )
    parser.add_argument(
        "--save-all-episodes",
        action="store_true",
        help="Save full per-episode predictions, provenance spans, and scores under per_seed[seed]['episodes'].",
    )
    parser.add_argument(
        "--save-episode-scores",
        action="store_true",
        help="Save exact EpisodeScore dicts under per_seed[seed]['episode_scores'] for lossless multi-GPU shard merging.",
    )
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = full split; >0 caps episodes for smoke timing")
    parser.add_argument("--triplet-ids", default="", help="Optional comma-separated triplet_id filter")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--split-shards-dir",
        type=Path,
        default=None,
        help="Split --eval-file into --num-shards balanced shard JSONL files under this directory and exit.",
    )
    parser.add_argument(
        "--merge-shards",
        nargs="+",
        type=Path,
        default=None,
        help="Merge per-GPU shard JSON reports into --output with exact recomputed aggregate metrics and exit.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "carveout_eval_3seed.json",
    )
    args = parser.parse_args(argv)

    all_episodes = load_episodes_jsonl(args.eval_file)
    if args.triplet_ids.strip():
        wanted_tids = {t.strip() for t in args.triplet_ids.split(",") if t.strip()}
        all_episodes = [ep for ep in all_episodes if ep.triplet_id in wanted_tids]
    if args.max_episodes > 0:
        all_episodes = all_episodes[: args.max_episodes]

    if args.split_shards_dir is not None:
        shard_paths = split_episodes_into_shard_files(all_episodes, args.num_shards, args.split_shards_dir)
        manifest = {
            "total_episodes": len(all_episodes),
            "num_shards": len(shard_paths),
            "shard_files": [str(p) for p in shard_paths],
        }
        print(json.dumps(manifest), flush=True)
        return 0

    if args.merge_shards is not None:
        shard_objs = [json.loads(p.read_text(encoding="utf-8")) for p in args.merge_shards]
        merged = merge_sharded_eval_reports(
            all_episodes,
            shard_objs,
            save_all_episodes=args.save_all_episodes,
            save_episode_scores=args.save_episode_scores,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(merged, indent=2), flush=True)
        return 0

    episodes = [ep for idx, ep in enumerate(all_episodes) if idx % max(1, args.num_shards) == args.shard_index]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    report = evaluate_sandbox_split(
        episodes,
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        seeds=seeds,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        batch_size=args.batch_size,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        force_final_turn_json=args.force_final_turn_json,
        save_all_episodes=args.save_all_episodes,
        save_episode_scores=args.save_episode_scores or (args.num_shards > 1),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
