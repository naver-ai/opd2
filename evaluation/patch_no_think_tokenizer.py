#!/usr/bin/env python3
# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
"""Download a model and patch its tokenizer_config.json to force no-think mode.

Handles three chat-template families:
  * Qwen3 (has `enable_thinking is defined and enable_thinking is false` block)
  * DeepSeek-R1-Distill (auto-appends `<｜Assistant｜><think>\\n`)
  * Qwen2.5-style (used by OpenThinker3; appends only `<|im_start|>assistant\\n`)

For each, the generation prompt is rewritten so it always ends in
`<think>\\n\\n</think>\\n\\n`, putting the model in no-think mode.

Usage:
    python patch_no_think_tokenizer.py <model_id> <output_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ── Qwen3 (1.7B / 4B / 8B / ...) ─────────────────────────────────────────────
QWEN3_OLD = (
    "{%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- endif %}"
)
QWEN3_NEW = "{{- '<think>\\n\\n</think>\\n\\n' }}"

# ── DeepSeek-R1-Distill (Qwen / Llama) ───────────────────────────────────────
DSR1_OLD = "<｜Assistant｜><think>\\n'}}"
DSR1_NEW = "<｜Assistant｜><think>\\n\\n</think>\\n\\n'}}"

# ── Qwen2.5-style (OpenThinker3, Qwen2.5-Instruct, etc.) ─────────────────────
QWEN25_OLD = (
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "{%- endif %}"
)
QWEN25_NEW = (
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}\n"
    "{%- endif %}"
)


def patch_template(tpl: str) -> tuple[str | None, str]:
    """Return (patched_template, family). family is 'unknown' on failure."""
    if QWEN3_OLD in tpl:
        return tpl.replace(QWEN3_OLD, QWEN3_NEW), "qwen3"
    if DSR1_OLD in tpl:
        return tpl.replace(DSR1_OLD, DSR1_NEW), "dsr1"
    if QWEN25_OLD in tpl:
        return tpl.replace(QWEN25_OLD, QWEN25_NEW), "qwen25"
    return None, "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_id", help="HuggingFace model id (e.g., Qwen/Qwen3-8B)")
    p.add_argument("output_dir", help="Local directory to materialize the patched model")
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip snapshot_download (assume output_dir already populated)",
    )
    args = p.parse_args()

    output_dir = Path(args.output_dir)

    if not args.skip_download:
        from huggingface_hub import snapshot_download

        print(
            f"[patch_no_think] downloading {args.model_id} -> {output_dir}",
            flush=True,
        )
        snapshot_download(
            repo_id=args.model_id,
            local_dir=str(output_dir),
        )

    cfg_path = output_dir / "tokenizer_config.json"
    if not cfg_path.exists():
        print(
            f"[patch_no_think] ERROR: {cfg_path} not found", file=sys.stderr, flush=True
        )
        return 1

    # Break any symlink so writes don't clobber the HF cache.
    if cfg_path.is_symlink():
        real_data = cfg_path.read_text(encoding="utf-8")
        cfg_path.unlink()
        cfg_path.write_text(real_data, encoding="utf-8")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tpl = cfg.get("chat_template")
    if not isinstance(tpl, str):
        print(
            "[patch_no_think] ERROR: chat_template missing or not a string",
            file=sys.stderr,
            flush=True,
        )
        return 1

    new_tpl, family = patch_template(tpl)
    if new_tpl is None:
        print(
            "[patch_no_think] ERROR: chat_template did not match any known family. "
            "Last 400 chars of template:",
            file=sys.stderr,
            flush=True,
        )
        print(tpl[-400:], file=sys.stderr, flush=True)
        return 1

    cfg["chat_template"] = new_tpl
    cfg_path.write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[patch_no_think] patched ({family}) -> {cfg_path}",
        flush=True,
    )

    # Sanity render
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(output_dir))
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": "ping"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if "<think>" in rendered and "</think>" in rendered:
            print("[patch_no_think] sanity OK: rendered prompt contains empty think block")
        else:
            print(
                "[patch_no_think] WARNING: rendered prompt missing <think></think>; "
                "tokenizer may not have picked up the patched template.",
                file=sys.stderr,
            )
    except Exception as e:
        print(f"[patch_no_think] sanity render skipped: {e}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
