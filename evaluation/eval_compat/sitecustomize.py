# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""Compat shims for running evalchemy (lm_eval 0.4.7) on the gemma4-eval2 image
(vLLM 0.23 / torch 2.11). Loaded automatically via PYTHONPATH (site imports
sitecustomize at interpreter startup). Every shim is a LAZY FALLBACK: on the
vllm012 image (qwen evals) the real modules exist and nothing here triggers.

vllm.transformers_utils.tokenizer.get_tokenizer:
vLLM >= 0.23 moved get_tokenizer to vllm.tokenizers. lm_eval's guarded
import block (`try: import ray; from vllm import LLM; ... from
vllm.transformers_utils.tokenizer import get_tokenizer; except
ModuleNotFoundError: pass`) then fails silently and eval dies later with
"name 'LLM' is not defined" / "name 'get_tokenizer' is not defined".
We register a meta-path finder LAST so it only serves the module when the
real one is absent.
"""

import importlib.abc
import importlib.machinery
import sys
import types

_ALIASES = ("vllm.transformers_utils", "vllm.transformers_utils.tokenizer")


class _VllmCompatLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        if spec.name == "vllm.transformers_utils":
            mod.__path__ = []  # namespace placeholder so child import proceeds
        return mod

    def exec_module(self, mod):
        if mod.__name__ == "vllm.transformers_utils.tokenizer":
            from vllm.tokenizers import get_tokenizer  # vllm >= 0.23 location
            mod.get_tokenizer = get_tokenizer


class _VllmCompatFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _ALIASES:
            return importlib.machinery.ModuleSpec(fullname, _VllmCompatLoader())
        return None


# Appended LAST: real modules (vllm 0.12) always win; we only catch the miss.
sys.meta_path.append(_VllmCompatFinder())
