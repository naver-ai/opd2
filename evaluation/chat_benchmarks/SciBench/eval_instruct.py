# Adapted from mlfoundations/evalchemy (Apache-2.0) — the generation/eval loop
# follows evalchemy's chat-benchmark adapters (HMMT/AMC23 template):
#   https://github.com/mlfoundations/evalchemy/tree/main/eval/chat_benchmarks
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""SciBench — university-level science problems (physics / chemistry / etc.).

Dataset: xw27/scibench  (692 textbook problems with numeric answers).
Fields used: problem_text, answer_number, unit.

Scoring: model produces a free-form solution with the final answer in
`\\boxed{...}`. We extract the boxed value, parse it as a float (stripping
units / commas), and accept if |pred - gold| <= max(0.05 * |gold|, 1e-3).
This 5% relative tolerance matches the original SciBench evaluation script.
"""
import logging
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from datasets import load_dataset

from eval.task import BaseBenchmark


PROMPT = (
    "Solve the following science problem step by step. "
    "Put your final numeric answer (without units) inside \\boxed{{...}} on the last line.\n\n"
    "{problem}"
)

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _extract_number(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    # 1) last \boxed{...}
    boxed = _BOXED_RE.findall(text)
    candidates = list(boxed) if boxed else []
    # 2) fallback: any number on the last non-empty line
    if not candidates:
        for line in reversed(text.strip().splitlines()):
            if line.strip():
                candidates.append(line)
                break
    for cand in reversed(candidates):
        nums = _NUM_RE.findall(cand)
        if nums:
            try:
                return float(nums[-1])
            except ValueError:
                continue
    return None


def _is_correct(pred: Optional[float], gold: float, rel_tol: float = 0.05) -> bool:
    if pred is None:
        return False
    tol = max(rel_tol * abs(gold), 1e-3)
    return abs(pred - gold) <= tol


class SciBenchBenchmark(BaseBenchmark):
    """SciBench textbook-level science MCQ."""

    def __init__(
        self,
        dataset_name: str = "xw27/scibench",
        split: str = "train",
        max_size: int = 0,           # 0 = full 692; override for smoke tests
        debug: bool = False,
        max_tokens: int = 32768,
        seed: List[int] = [0, 1234, 1234, 1234],
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(logger=logger, system_instruction=system_instruction)
        self.dataset_name = dataset_name
        self.split = split
        self.max_size = max_size
        self.debug = debug
        self.max_new_tokens = max_tokens
        self.seed = seed
        self.n_repeat = 1  # overridden by extended_eval_setting.py if listed

    def load_questions(self) -> List[Dict[str, Any]]:
        ds = load_dataset(self.dataset_name, split=self.split)
        examples = []
        for ex in ds:
            try:
                gold = float(ex["answer_number"])
            except (TypeError, ValueError):
                continue
            examples.append({
                "problem": ex["problem_text"],
                "answer": gold,
                "unit": ex.get("unit", ""),
                "problemid": ex.get("problemid", ""),
                "source": ex.get("source", ""),
            })
        if self.debug:
            examples = examples[:2]
        elif self.max_size and self.max_size > 0:
            examples = examples[: self.max_size]
        limit = int(os.environ.get("EVAL_DEBUG_LIMIT", "0") or "0")
        if limit > 0:
            examples = examples[:limit]
        return examples

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        examples = self.load_questions()
        all_outputs = []
        for i in range(self.n_repeat):
            seed = [s + i for s in self.seed]
            instances = []
            for idx, ex in enumerate(examples):
                messages = [{"role": "user", "content": PROMPT.format(problem=ex["problem"])}]
                templated = self._prepare_messages(messages, model)
                inst = Instance(
                    "generate_until",
                    ex,
                    (
                        templated,
                        {
                            "do_sample": False,
                            "max_new_tokens": self.max_new_tokens,
                            "temperature": 0.7,
                            "seed": seed,
                        },
                    ),
                    idx,
                )
                inst.repeat_idx = i
                inst.metadata = {"problem_id": str(ex.get("problemid", idx))}
                instances.append(inst)
            self.logger.info(f"Generating responses for SciBench (rep {i+1}/{self.n_repeat})...")
            outputs = self.compute(model, instances)
            all_outputs.append(outputs)
        if model.rank != 0:
            return None

        for ex, outs in zip(examples, zip(*all_outputs)):
            ex["model_outputs"] = list(outs)
            ex["model_answers"] = [_extract_number(o) for o in outs]
        return {"examples": examples}

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        if results is None:
            return None
        examples = results["examples"]
        n = len(examples)
        all_results = []
        for i in range(self.n_repeat):
            solved = 0
            for ex in examples:
                if _is_correct(ex["model_answers"][i], ex["answer"]):
                    solved += 1
            all_results.append({
                "repetition": i + 1,
                "num_total": n,
                "num_solved": solved,
                "accuracy": solved / max(n, 1),
            })
        accuracy_avg = float(np.mean([r["accuracy"] for r in all_results]))
        accuracy_std_err = float(np.std([r["accuracy"] for r in all_results])) / float(np.sqrt(self.n_repeat))
        results.update({
            "num_total": n,
            "accuracy_avg": accuracy_avg,
            "accuracy_std_err": accuracy_std_err,
            "run_stats": all_results,
            "num_repeat": self.n_repeat,
        })
        return results
