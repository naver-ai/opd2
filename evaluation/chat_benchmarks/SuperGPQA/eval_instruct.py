# Adapted from mlfoundations/evalchemy (Apache-2.0) — the generation/eval loop
# follows evalchemy's chat-benchmark adapters (HMMT/AMC23 template):
#   https://github.com/mlfoundations/evalchemy/tree/main/eval/chat_benchmarks
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""SuperGPQA — graduate-level MCQ across 13 disciplines (~26.5K Q).

Dataset: m-a-p/SuperGPQA  (10-choice MCQ; answer_letter A–J).
Fields used: question, options (list of 10), answer_letter, discipline.

Full dataset (26.5K) is too large for routine eval. We sub-sample by
`size_per_discipline` (default 50 → ~650 Q across 13 disciplines), stratified.

Scoring: model output should contain "Final Answer: X" or `\\boxed{X}` where
X is a letter A–J. Extract and compare to `answer_letter`.
"""
import logging
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from datasets import load_dataset

from eval.task import BaseBenchmark


PROMPT = (
    "Answer the following multiple-choice question. Reason step by step and "
    "write your final letter (A through J) inside \\boxed{{...}} on the last line.\n\n"
    "{question}\n\n"
    "{options_block}"
)

_BOXED_RE = re.compile(r"\\boxed\{\s*([A-J])\s*\}")
_FINAL_RE = re.compile(r"(?:final\s+answer|the\s+answer\s+is|answer)[\s:]*\(?([A-J])\b", re.IGNORECASE)
_LETTER_RE = re.compile(r"\b([A-J])\b")


def _extract_letter(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    m = _BOXED_RE.search(text)
    if m:
        return m.group(1).upper()
    m = _FINAL_RE.search(text)
    if m:
        return m.group(1).upper()
    # Fallback: last A–J letter on its own in the last non-empty line.
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        letters = _LETTER_RE.findall(line)
        if letters:
            return letters[-1].upper()
    return None


def _format_options(options: List[str]) -> str:
    return "\n".join(f"{chr(ord('A')+i)}. {opt}" for i, opt in enumerate(options))


class SuperGPQABenchmark(BaseBenchmark):
    """SuperGPQA graduate-level MCQ across 13 disciplines."""

    def __init__(
        self,
        dataset_name: str = "m-a-p/SuperGPQA",
        split: str = "train",
        size_per_discipline: int = 50,
        debug: bool = False,
        max_tokens: int = 32768,
        seed: int = 0,
        seeds: List[int] = [0, 1234, 1234, 1234],
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(logger=logger, system_instruction=system_instruction)
        self.dataset_name = dataset_name
        self.split = split
        self.size_per_discipline = size_per_discipline
        self.debug = debug
        self.max_new_tokens = max_tokens
        self.seed = seeds  # for generation
        self.subsample_seed = seed
        self.n_repeat = 1  # overridden by extended_eval_setting.py if listed

    def load_questions(self) -> List[Dict[str, Any]]:
        ds = load_dataset(self.dataset_name, split=self.split)
        # Stratified sub-sample by discipline.
        rng = np.random.RandomState(self.subsample_seed)
        by_disc: Dict[str, List[int]] = defaultdict(list)
        for i, ex in enumerate(ds):
            by_disc[ex["discipline"]].append(i)
        keep_idx: List[int] = []
        for disc, idxs in by_disc.items():
            if self.size_per_discipline > 0 and len(idxs) > self.size_per_discipline:
                idxs = rng.choice(idxs, size=self.size_per_discipline, replace=False).tolist()
            keep_idx.extend(idxs)
        keep_idx.sort()

        examples = []
        for i in keep_idx:
            ex = ds[i]
            examples.append({
                "uuid": ex["uuid"],
                "question": ex["question"],
                "options": list(ex["options"]),
                "answer_letter": ex["answer_letter"].upper(),
                "discipline": ex["discipline"],
            })
        if self.debug:
            examples = examples[:2]
        limit = int(os.environ.get("EVAL_DEBUG_LIMIT", "0") or "0")
        if limit > 0:
            examples = examples[:limit]
        self.logger.info(
            f"SuperGPQA: loaded {len(examples)} examples across {len(by_disc)} disciplines"
        )
        return examples

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        examples = self.load_questions()
        all_outputs = []
        for i in range(self.n_repeat):
            seed = [s + i for s in self.seed]
            instances = []
            for idx, ex in enumerate(examples):
                content = PROMPT.format(
                    question=ex["question"],
                    options_block=_format_options(ex["options"]),
                )
                templated = self._prepare_messages([{"role": "user", "content": content}], model)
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
                inst.metadata = {"problem_id": ex["uuid"], "discipline": ex["discipline"]}
                instances.append(inst)
            self.logger.info(f"Generating responses for SuperGPQA (rep {i+1}/{self.n_repeat})...")
            outputs = self.compute(model, instances)
            all_outputs.append(outputs)
        if model.rank != 0:
            return None

        for ex, outs in zip(examples, zip(*all_outputs)):
            ex["model_outputs"] = list(outs)
            ex["model_answers"] = [_extract_letter(o) for o in outs]
        return {"examples": examples}

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        if results is None:
            return None
        examples = results["examples"]
        n = len(examples)
        all_results = []
        per_disc_avg: Dict[str, List[int]] = defaultdict(list)
        for i in range(self.n_repeat):
            solved = 0
            per_disc: Dict[str, List[int]] = defaultdict(list)
            for ex in examples:
                ok = ex["model_answers"][i] == ex["answer_letter"]
                solved += int(ok)
                per_disc[ex["discipline"]].append(int(ok))
                per_disc_avg[ex["discipline"]].append(int(ok))
            all_results.append({
                "repetition": i + 1,
                "num_total": n,
                "num_solved": solved,
                "accuracy": solved / max(n, 1),
                "per_discipline": {k: float(np.mean(v)) for k, v in per_disc.items()},
            })
        accuracy_avg = float(np.mean([r["accuracy"] for r in all_results]))
        accuracy_std_err = float(np.std([r["accuracy"] for r in all_results])) / float(np.sqrt(self.n_repeat))
        results.update({
            "num_total": n,
            "accuracy_avg": accuracy_avg,
            "accuracy_std_err": accuracy_std_err,
            "per_discipline_avg": {k: float(np.mean(v)) for k, v in per_disc_avg.items()},
            "run_stats": all_results,
            "num_repeat": self.n_repeat,
        })
        return results
