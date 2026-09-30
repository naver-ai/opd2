# Adapted from mlfoundations/evalchemy (Apache-2.0) — the generation/eval loop
# follows evalchemy's chat-benchmark adapters (HMMT/AMC23 template):
#   https://github.com/mlfoundations/evalchemy/tree/main/eval/chat_benchmarks
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""Shared helper for Reasoning Gym benchmarks.

Imported by each `RG{Category}/eval_instruct.py` via sys.path injection.
Wraps `reasoning_gym.create_dataset(...)` -> evalchemy chat benchmark pattern.

NOTE on scoring: the default RG `score_answer` is substring match with score =
len(oracle) / len(answer) when the oracle is contained in the candidate. Feeding
a multi-thousand-token reasoning trace yields scores near 0 even when the model
is correct. We therefore extract a final answer from the model output before
calling `score_answer` — `\\boxed{...}` first, then "Final answer: ...", then
last non-empty line as a fallback.
"""
import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM

from eval.task import BaseBenchmark

import reasoning_gym as rg

PROMPT = (
    "{question}\n\n"
    "Please reason step by step, and put your final answer within "
    "\\boxed{{...}} on the last line."
)


_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_FINAL_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer)[\s:=]*([^\n]+)",
    re.IGNORECASE,
)


def _extract_answer(text: Optional[str]) -> str:
    """Pull the model's final answer out of a free-form chain-of-thought response.

    Priority: last `\\boxed{X}` > last "Final answer: X" sentence > last
    non-empty line. Falls back to the full text only when nothing else matches —
    that preserves RG's default substring behavior for stubbornly unstructured
    outputs.
    """
    if not text:
        return ""
    boxed = _last_boxed_balanced(text)
    if boxed is not None:
        return _normalize_answer(boxed)
    matches = _BOXED_RE.findall(text)
    if matches:
        return _normalize_answer(matches[-1])
    matches = _FINAL_RE.findall(text)
    if matches:
        return _normalize_answer(matches[-1].strip().rstrip("."))
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line:
            return _normalize_answer(line)
    return text.strip()


def _last_boxed_balanced(text: str) -> Optional[str]:
    """Content of the last `\\boxed{...}` with balanced braces (any depth)."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j = k = i + len("\\boxed{")
    depth = 1
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


_WRAP_RE = re.compile(r"^\\(?:text|texttt|textbf|mathrm|mathtt|mbox)\s*\{(.*)\}$", re.DOTALL)


def _normalize_answer(s: str) -> str:
    """Strip LaTeX/markdown wrappers that RG's exact/substring scorers penalize:
    `\\text{clc}` scores 0.02 on palindrome_generation, `CLOSED.` 0.97 on caesar."""
    s = s.strip()
    for _ in range(3):
        m = _WRAP_RE.match(s)
        if m:
            s = m.group(1).strip()
        if len(s) >= 2 and s[0] == s[-1] == "$":
            s = s[1:-1].strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in "`'\"" and s[0] not in s[1:-1]:
            s = s[1:-1].strip()
    if not s.startswith("["):
        s = s.rstrip(".").strip()
    return s


class RGBenchmarkBase(BaseBenchmark):
    """Generic Reasoning Gym wrapper. Subclasses set TASK_NAMES and BENCHMARK_NAME."""

    TASK_NAMES: List[str] = []  # rg dataset factory names for this category
    BENCHMARK_NAME: str = "RG"

    def __init__(
        self,
        size_per_task: int = 20,
        debug: bool = False,
        max_tokens: int = 32768,
        seed: List[int] = [0, 1234, 1234, 1234],
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(logger=logger, system_instruction=system_instruction)
        self.size_per_task = size_per_task
        self.debug = debug
        self.max_new_tokens = max_tokens
        self.seed = seed
        self.n_repeat = 1
        self._datasets: Dict[str, Any] = {}

    def load_questions(self) -> List[Dict[str, Any]]:
        out = []
        for task_name in self.TASK_NAMES:
            try:
                ds = rg.create_dataset(task_name, size=self.size_per_task, seed=self.seed[0])
            except Exception as e:
                self.logger.warning(f"[RG] failed to create {task_name}: {e}")
                continue
            self._datasets[task_name] = ds
            for i, ex in enumerate(ds):
                out.append({
                    "task_name": task_name,
                    "local_idx": i,
                    "question": ex["question"],
                    "answer": ex["answer"],
                    "metadata": ex.get("metadata", {}),
                    "_entry": ex,  # full RG entry for scoring
                })
        return out

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        examples = self.load_questions()
        all_outputs = []

        for i in range(self.n_repeat):
            all_instances = []
            seed = [s + i for s in self.seed]
            for idx, example in enumerate(examples):
                messages = [
                    {"role": "user", "content": PROMPT.format(question=example["question"])}
                ]
                templated_messages = self._prepare_messages(messages, model)
                instance = Instance(
                    "generate_until",
                    example,
                    (
                        templated_messages,
                        {
                            "do_sample": False,
                            "max_new_tokens": self.max_new_tokens,
                            "temperature": 0.7,
                            "seed": seed,
                        },
                    ),
                    idx,
                )
                instance.repeat_idx = i
                instance.metadata = {
                    "problem_id": f"{example['task_name']}/{example['local_idx']}",
                    "expected_answer": str(example["answer"]),
                }
                all_instances.append(instance)
            self.logger.info(f"Generating responses for {self.BENCHMARK_NAME}...")
            outputs = self.compute(model, all_instances)
            all_outputs.append(outputs)

        if model.rank != 0:
            return None

        # Drop the _entry helper from saved output to avoid huge JSONs
        serializable = []
        for example, outs in zip(examples, zip(*all_outputs)):
            keep = {k: v for k, v in example.items() if k != "_entry"}
            keep["model_outputs"] = list(outs)
            keep["model_answers"] = list(outs)  # raw text; RG scorer parses
            keep["label"] = []
            keep["_entry"] = example["_entry"]  # retained internally for scoring
            serializable.append(keep)
        return {"examples": serializable}

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        if results is None:
            return None
        examples = results["examples"]
        all_results = []
        for i in range(self.n_repeat):
            total = 0
            per_task_scores: Dict[str, List[float]] = {}
            for example in examples:
                task_name = example["task_name"]
                entry = example["_entry"]
                ds = self._datasets.get(task_name)
                if ds is None:
                    continue
                extracted = _extract_answer(example["model_outputs"][i])
                try:
                    score = float(ds.score_answer(answer=extracted, entry=entry))
                except Exception:
                    score = 0.0
                example.setdefault("extracted_answers", []).append(extracted)
                example["label"].append(score)
                per_task_scores.setdefault(task_name, []).append(score)
                total += score
            n = sum(len(v) for v in per_task_scores.values())
            all_results.append({
                "repetition": i + 1,
                "num_total": n,
                "score_avg": total / max(n, 1),
                "per_task": {k: float(np.mean(v)) for k, v in per_task_scores.items()},
            })

        # Strip _entry from final saved examples
        for ex in examples:
            ex.pop("_entry", None)

        score_avg = float(np.mean([r["score_avg"] for r in all_results]))
        results.update(
            {
                "num_total": all_results[0]["num_total"] if all_results else 0,
                "accuracy_avg": score_avg,
                "run_stats": all_results,
                "num_repeat": self.n_repeat,
            }
        )
        return results
