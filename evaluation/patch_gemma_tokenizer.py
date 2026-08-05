#!/usr/bin/env python3
# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
"""Download a Gemma model and patch its config so eval generation stops properly.

Why this exists
---------------
evalchemy / lm-eval derive the generation stop signal from the model's EOS token
(tokenizer_config.json `eos_token`, generation_config.json `eos_token_id`); the
benchmarks pass no explicit `until` stop strings.

Gemma chat models terminate an assistant turn with a *turn-close* token, NOT with
`<eos>`:
  * Gemma 2/3  -> `<end_of_turn>` (id 106)
  * Gemma 4    -> `<turn|>`       (id 106)   [ `<|turn>`=105 is the turn *open* ]

But fine-tuned checkpoints often ship generation_config.json with a flattened
`eos_token_id` (e.g. just `1` = `<eos>`), dropping the turn-close id. Result:
during eval the model emits the turn-close token, nothing stops on it, and
generation runs to max_tokens spamming it (observed on Gemma3-4B: 400k-char
outputs, broken code-block extraction, wasted compute).

Fix (family-agnostic): ensure the turn-close token + `<eos>` are BOTH stop tokens.
  * generation_config.json `eos_token_id` -> union(existing, {<eos>, turn-close})  (vLLM honors this)
  * tokenizer_config.json  `eos_token`     -> turn-close token                       (lm-eval single-EOS `until`)

The union preserves whatever the base model already had (e.g. Gemma 4 ships
`[1, 106, 50]`, keeping `<|tool_response>`=50), and *restores* the turn-close id
when training flattened it. Token ids are resolved by name / from the chat
template, never hardcoded, so this works across Gemma 3 and Gemma 4 variants.

Kept separate from patch_no_think_tokenizer.py on purpose: Gemma has no
think / no-think distinction, so bundling it there would be misleading.

Usage:
    python patch_gemma_tokenizer.py <model_id> <output_dir> [--skip-download]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Known turn-close token names across the Gemma family (resolved by name).
KNOWN_TURN_CLOSE = ["<end_of_turn>", "<turn|>"]
# tokenizer_config.eos_token becomes this (first that resolves).
PRIMARY_EOS_PREFERENCE = ["<end_of_turn>", "<turn|>"]


def _is_turn_close(name: str) -> bool:
    """A token that CLOSES an assistant turn (not the opener).

    Verified against:
      * Gemma3 `<end_of_turn>` (close) vs `<start_of_turn>` (open)
      * Gemma4 `<turn|>`       (close) vs `<|turn>`         (open)
    Opener convention `<|...>` is excluded; `start` is excluded.
    """
    n = name.lower()
    if "turn" not in n:
        return False
    if "start" in n:
        return False
    if name.startswith("<|"):  # `<|turn>` = opener
        return False
    return True


def load_name_to_id(output_dir: Path) -> dict[str, int]:
    """Build a special-token name -> id map WITHOUT loading the model.

    Reads tokenizer.json (`added_tokens`) and tokenizer_config.json
    (`added_tokens_decoder`). Avoiding AutoTokenizer keeps this independent of
    the installed transformers version (Gemma4's tokenizer needs transformers
    5.x, which may not match the patching environment).
    """
    name_to_id: dict[str, int] = {}
    tj = output_dir / "tokenizer.json"
    if tj.exists():
        data = json.loads(tj.read_text(encoding="utf-8"))
        for a in data.get("added_tokens", []) or []:
            if "content" in a and "id" in a:
                name_to_id[a["content"]] = a["id"]
    tc = output_dir / "tokenizer_config.json"
    if tc.exists():
        data = json.loads(tc.read_text(encoding="utf-8"))
        for tid, info in (data.get("added_tokens_decoder") or {}).items():
            if isinstance(info, dict) and "content" in info:
                name_to_id.setdefault(info["content"], int(tid))
    return name_to_id


def load_chat_template(output_dir: Path) -> str | None:
    """chat template lives in chat_template.jinja (Gemma4) or tokenizer_config/chat_template.json (Gemma3)."""
    jinja = output_dir / "chat_template.jinja"
    if jinja.exists():
        return jinja.read_text(encoding="utf-8")
    ctj = output_dir / "chat_template.json"
    if ctj.exists():
        try:
            return json.loads(ctj.read_text(encoding="utf-8")).get("chat_template")
        except Exception:
            pass
    tc = output_dir / "tokenizer_config.json"
    if tc.exists():
        tpl = json.loads(tc.read_text(encoding="utf-8")).get("chat_template")
        if isinstance(tpl, str):
            return tpl
    return None


def _materialize(path: Path) -> None:
    """Break a symlink so writes don't clobber the shared HF cache."""
    if path.is_symlink():
        data = path.read_text(encoding="utf-8")
        path.unlink()
        path.write_text(data, encoding="utf-8")


def _normalize_eos(v) -> list[int]:
    if v is None:
        return []
    if isinstance(v, int):
        return [v]
    if isinstance(v, list):
        return [x for x in v if isinstance(x, int)]
    return []


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_id", help="HF model id or local path (e.g., google/gemma-4-E4B-it)")
    p.add_argument("output_dir", help="Local directory to materialize the patched model")
    p.add_argument("--skip-download", action="store_true", help="Assume output_dir already populated")
    args = p.parse_args()

    output_dir = Path(args.output_dir)

    if not args.skip_download:
        from huggingface_hub import snapshot_download

        print(f"[patch_gemma] downloading {args.model_id} -> {output_dir}", flush=True)
        snapshot_download(repo_id=args.model_id, local_dir=str(output_dir))

    name_to_id = load_name_to_id(output_dir)
    chat_template = load_chat_template(output_dir)

    # --- collect turn-close token names: known list + chat-template scan ------
    turn_close_names: list[str] = []
    for n in KNOWN_TURN_CLOSE:
        if n in name_to_id and n not in turn_close_names:
            turn_close_names.append(n)
    if chat_template:
        for cand in set(re.findall(r"<[^<>\s]+>", chat_template)):
            if _is_turn_close(cand) and cand in name_to_id and cand not in turn_close_names:
                turn_close_names.append(cand)

    if not turn_close_names:
        print(
            "[patch_gemma] ERROR: no turn-close token found (e.g. '<end_of_turn>' / '<turn|>'); "
            "is this a Gemma chat model?",
            file=sys.stderr,
            flush=True,
        )
        return 1

    # stop-token ids we want present = existing eos ∪ {turn-close} ∪ {<eos>}
    stop_ids: set[int] = set()
    for n in turn_close_names:
        stop_ids.add(name_to_id[n])
    eos_id = name_to_id.get("<eos>")
    if eos_id is not None:
        stop_ids.add(eos_id)

    resolved = ", ".join(f"{n}={name_to_id[n]}" for n in turn_close_names)
    print(f"[patch_gemma] turn-close tokens: {resolved}" + (f"; <eos>={eos_id}" if eos_id is not None else ""), flush=True)

    # --- patch generation_config.json (vLLM reads eos_token_id here) ----------
    gen_path = output_dir / "generation_config.json"
    if gen_path.exists():
        _materialize(gen_path)
        gen = json.loads(gen_path.read_text(encoding="utf-8"))
        before = _normalize_eos(gen.get("eos_token_id"))
        merged = sorted(set(before) | stop_ids)
        gen["eos_token_id"] = merged if len(merged) > 1 else (merged[0] if merged else None)
        gen_path.write_text(json.dumps(gen, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[patch_gemma] generation_config.eos_token_id: {gen.get('eos_token_id')} (was {before or 'unset'})", flush=True)
    else:
        print("[patch_gemma] WARN: generation_config.json not found (skipped)", flush=True)

    # --- patch tokenizer_config.json (lm-eval single-EOS `until`) -------------
    primary_eos = next((n for n in PRIMARY_EOS_PREFERENCE if n in turn_close_names), turn_close_names[0])
    tcfg_path = output_dir / "tokenizer_config.json"
    if not tcfg_path.exists():
        print(f"[patch_gemma] ERROR: {tcfg_path} not found", file=sys.stderr, flush=True)
        return 1
    _materialize(tcfg_path)
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
    old_eos = tcfg.get("eos_token")
    tcfg["eos_token"] = primary_eos
    tcfg_path.write_text(json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[patch_gemma] tokenizer_config.eos_token: {old_eos!r} -> {primary_eos!r}", flush=True)

    # --- sanity (re-read files; no model load, version-independent) -----------
    tcfg_after = json.loads(tcfg_path.read_text(encoding="utf-8")).get("eos_token")
    gen_after = _normalize_eos(json.loads(gen_path.read_text(encoding="utf-8")).get("eos_token_id")) if gen_path.exists() else []
    if tcfg_after == primary_eos and name_to_id[primary_eos] in gen_after:
        print(f"[patch_gemma] sanity OK: eos_token={primary_eos}, turn-close id in generation_config", flush=True)
    else:
        print(f"[patch_gemma] WARN: post-patch eos_token={tcfg_after!r}, gen eos={gen_after}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
