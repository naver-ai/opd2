# Adapted from huggingface/open-r1 (Apache-2.0):
#   https://github.com/huggingface/open-r1/blob/main/src/open_r1/utils/model_utils.py
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

from trl import ModelConfig, get_kbit_device_map, get_quantization_config

from ..configs import GRPOConfig


def load_causal_lm(model_id_or_path: str, *, freeze_vision: bool = False, **from_pretrained_kwargs):
    """Load a causal LM, auto-handling multimodal checkpoints (e.g. Gemma3-4B/12B/27B).

    Text-only checkpoints (Qwen3, Gemma3-1B `gemma3_text`, ...) load via
    AutoModelForCausalLM — identical to the previous behavior. Multimodal checkpoints
    (config exposes a `text_config`, e.g. Gemma3ForConditionalGeneration) instead load
    via AutoModelForImageTextToText and are used TEXT-ONLY: their
    `forward(input_ids, attention_mask, logits_to_keep=...)` returns text logits
    [B, T, vocab], and their parameter names (`model.language_model.*`) match what vLLM
    loads for the same checkpoint, so trl's weight-sync stays consistent (extracting a
    bare text model would rename params and break the sync).

    Also mirrors `text_config.vocab_size` onto `config.vocab_size` so downstream code that
    reads `model.config.vocab_size` (e.g. the reward V_min) works unchanged — composite
    multimodal configs only expose vocab_size under `text_config`.

    freeze_vision (student/policy only): freeze the vision tower + projector so DeepSpeed
    does not allocate optimizer state for them or error on unused params (text-only forward
    never produces vision gradients). No effect on text-only checkpoints.
    """
    from transformers import AutoConfig

    trust = from_pretrained_kwargs.get("trust_remote_code", False)
    is_multimodal = False
    try:
        cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=trust)
        is_multimodal = getattr(cfg, "text_config", None) is not None
    except Exception:
        is_multimodal = False

    if not is_multimodal:
        return AutoModelForCausalLM.from_pretrained(model_id_or_path, **from_pretrained_kwargs)

    from transformers import AutoModelForImageTextToText

    # Composite multimodal wrappers (Gemma3ForConditionalGeneration) don't accept
    # use_cache in __init__ (unlike text-only models where it's a config kwarg).
    # Pop it here and apply to the text_config after load so gradient_checkpointing
    # still disables the KV cache.
    use_cache = from_pretrained_kwargs.pop("use_cache", None)
    model = AutoModelForImageTextToText.from_pretrained(model_id_or_path, **from_pretrained_kwargs)
    if use_cache is not None:
        try:
            model.config.get_text_config().use_cache = use_cache
        except Exception:
            model.config.use_cache = use_cache
    try:
        model.config.vocab_size = model.config.get_text_config().vocab_size
    except Exception:
        pass
    if freeze_vision:
        for name, p in model.named_parameters():
            if ("vision_tower" in name) or ("multi_modal_projector" in name) or ("vision_model" in name):
                p.requires_grad_(False)
    return model


def save_processor_configs(model_id_or_path: str, output_dir: str) -> None:
    """Copy multimodal processor config files from the base model into a saved checkpoint.

    Trainer._save() only persists the model + tokenizer, so multimodal checkpoints
    (e.g. Gemma3) end up without preprocessor_config.json / processor_config.json /
    chat_template.json — and vLLM then fails to load them ("Can't load image
    processor ..."). Weights are complete (vision tower is in the state_dict);
    only these config JSONs are missing.

    No-op for text-only models (the files don't exist upstream → nothing copied).
    Never overwrites files already present in output_dir.
    """
    import os
    import shutil

    from transformers.utils import cached_file

    for fname in ("preprocessor_config.json", "processor_config.json", "chat_template.json"):
        dst = os.path.join(output_dir, fname)
        if os.path.exists(dst):
            continue
        try:
            src = cached_file(
                model_id_or_path,
                fname,
                _raise_exceptions_for_missing_entries=False,
            )
        except Exception:
            src = None
        if src:
            try:
                shutil.copyfile(src, dst)
                print(f"  [save_processor_configs] copied {fname} -> {output_dir}", flush=True)
            except Exception:
                pass


def restore_missing_base_tensors(model_id_or_path: str, output_dir: str) -> None:
    """Re-add checkpoint tensors that exist in the base repo but not in our save.

    Gemma4 E4B: the HF implementation gives KV-shared layers (last
    num_kv_shared_layers) NO k_proj/v_proj/k_norm modules at all, so
    save_pretrained never writes them — but the official repo ships duplicated
    copies and vLLM's Gemma4 loader requires them ("Following weights were not
    initialized from checkpoint"). Those weights are untouched by training
    (they don't exist in the training graph), so copying the base values back
    is exact.

    Cheap no-op for models whose key sets already match (Qwen etc.): only key
    lists are compared before any tensor is loaded.
    """
    import json
    import os

    from transformers.utils import cached_file

    try:
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file

        out_file = os.path.join(output_dir, "model.safetensors")
        out_index = os.path.join(output_dir, "model.safetensors.index.json")
        if os.path.exists(out_file):
            with safe_open(out_file, framework="pt") as f:
                saved_keys = set(f.keys())
        elif os.path.exists(out_index):
            saved_keys = set(json.load(open(out_index))["weight_map"])
        else:
            return

        # base repo tensor keys (single-file or sharded)
        base_files = []
        idx = cached_file(model_id_or_path, "model.safetensors.index.json",
                          _raise_exceptions_for_missing_entries=False)
        if idx:
            wm = json.load(open(idx))["weight_map"]
            base_keys = set(wm)
            shards = sorted(set(wm.values()))
            base_files = [cached_file(model_id_or_path, s) for s in shards]
        else:
            single = cached_file(model_id_or_path, "model.safetensors",
                                 _raise_exceptions_for_missing_entries=False)
            if not single:
                return
            base_files = [single]
            with safe_open(single, framework="pt") as f:
                base_keys = set(f.keys())

        missing = base_keys - saved_keys
        if not missing:
            return
        if not os.path.exists(out_file):
            print(f"  [restore_missing_base_tensors] {len(missing)} keys missing but "
                  f"checkpoint is sharded — skipping (unhandled layout)", flush=True)
            return

        tensors = load_file(out_file)
        found = 0
        for bf in base_files:
            with safe_open(bf, framework="pt") as f:
                for k in f.keys():
                    if k in missing:
                        tensors[k] = f.get_tensor(k)
                        found += 1
        save_file(tensors, out_file, metadata={"format": "pt"})
        print(f"  [restore_missing_base_tensors] restored {found}/{len(missing)} "
              f"base tensors -> {out_file}", flush=True)
    except Exception as e:
        print(f"  [restore_missing_base_tensors] skipped ({type(e).__name__}: {e})", flush=True)


def get_tokenizer(model_args: ModelConfig, training_args: GRPOConfig) -> PreTrainedTokenizer:
    """Get the tokenizer for the model."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        # trl>=1.7 ModelConfig dropped trust_remote_code
        trust_remote_code=getattr(model_args, "trust_remote_code", False),
    )

    if training_args.chat_template is not None:
        tokenizer.chat_template = training_args.chat_template

    # Extend model_max_length to match actual max_position_embeddings.
    # The tokenizer default (e.g. 16384) is conservative; the model supports
    # much longer sequences via RoPE (e.g. 131072).  Without this, the
    # tokenizer emits a noisy warning when ansrpo reward prompts slightly
    # exceed the default limit.

    return tokenizer


def get_model(model_args: ModelConfig, training_args: GRPOConfig) -> AutoModelForCausalLM:
    """Get the model"""
    # trl>=1.7 ModelConfig renamed torch_dtype -> dtype and dropped trust_remote_code
    _dtype = getattr(model_args, "torch_dtype", None)
    if _dtype is None:
        _dtype = getattr(model_args, "dtype", None)
    torch_dtype = _dtype if _dtype in ["auto", None] else getattr(torch, _dtype)
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=getattr(model_args, "trust_remote_code", False),
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    # freeze_vision: for multimodal checkpoints (e.g. Gemma3-4B/27B) train text-only.
    # No-op for text-only checkpoints (Qwen3, Gemma3-1B, ...).
    model = load_causal_lm(
        model_args.model_name_or_path,
        freeze_vision=True,
        **model_kwargs,
    )
    return model
