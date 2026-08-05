# Adapted from mlfoundations/evalchemy (Apache-2.0) — the generation/eval loop
# follows evalchemy's chat-benchmark adapters (HMMT/AMC23 template):
#   https://github.com/mlfoundations/evalchemy/tree/main/eval/chat_benchmarks
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""OlympiadBench chat-benchmark adapter for evalchemy.

Based on the HMMT/AMC23 template. Uses Hothan/OlympiadBench (Math English
Competition subset OE_TO_maths_en_COMP). Answers are stored as a list; we
take the first entry. Scoring uses hendrycks_math is_equiv on \\boxed{}
extraction (fallback if the dedicated math_verify path is unavailable).
"""
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.tasks.hendrycks_math.utils import is_equiv, last_boxed_only_string, remove_boxed

from datasets import load_dataset
from eval.task import BaseBenchmark

PROMPT = (
    "Problem: {problem}\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}.\n"
    "Answer:"
)


def _extract_boxed(text: str) -> str:
    try:
        s = last_boxed_only_string(text)
        if s is None:
            return ""
        return remove_boxed(s)
    except Exception:
        return ""


class OlympiadBenchBenchmark(BaseBenchmark):
    """OlympiadBench (English Math Competition, OE_TO_maths_en_COMP)."""

    def __init__(
        self,
        dataset_name: str = "Hothan/OlympiadBench",
        dataset_subset: str = "OE_TO_maths_en_COMP",
        debug: bool = False,
        max_tokens: int = 32768,
        seed: List[int] = [0, 1234, 1234, 1234],
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(logger=logger, system_instruction=system_instruction)
        self.dataset_name = dataset_name
        self.dataset_subset = dataset_subset
        self.debug = debug
        self.max_new_tokens = max_tokens
        self.seed = seed
        self.n_repeat = 1

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        examples = self.load_questions()
        all_outputs = []

        for i in range(self.n_repeat):
            all_instances = []
            seed = [s + i for s in self.seed]

            for idx, example in enumerate(examples):
                messages = [
                    {"role": "user", "content": PROMPT.format(problem=example["question"])},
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
                # final_answer is a list; take first entry as the canonical answer
                expected = example["final_answer"][0] if example.get("final_answer") else ""
                instance.metadata = {
                    "problem_id": str(example.get("id", idx)),
                    "expected_answer": str(expected),
                }
                all_instances.append(instance)

            self.logger.info("Generating responses for OlympiadBench...")
            outputs = self.compute(model, all_instances)
            all_outputs.append(outputs)

        if model.rank != 0:
            return None

        for example, outputs in zip(examples, zip(*all_outputs)):
            example["model_outputs"] = list(outputs)
            example["model_answers"] = [_extract_boxed(o) for o in outputs]
            example["label"] = []
        return {"examples": examples}

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        if results is None:
            return None

        examples = results["examples"]
        num_questions = len(examples)
        all_results = []
        for i in range(self.n_repeat):
            solved = 0
            for example in examples:
                gold = example["final_answer"][0] if example.get("final_answer") else ""
                pred = example["model_answers"][i]
                try:
                    is_correct = bool(is_equiv(str(pred), str(gold)))
                except Exception:
                    is_correct = False
                example["label"].append(is_correct)
                solved += int(is_correct)
            all_results.append(
                {
                    "repetition": i + 1,
                    "num_total": num_questions,
                    "num_solved": solved,
                    "accuracy": solved / max(num_questions, 1),
                }
            )

        solved_avg = float(np.mean([r["num_solved"] for r in all_results]))
        accuracy_avg = float(np.mean([r["accuracy"] for r in all_results]))
        accuracy_std_err = float(np.std([r["accuracy"] for r in all_results]) / np.sqrt(self.n_repeat))

        results.update(
            {
                "num_total": num_questions,
                "solved_avg": solved_avg,
                "run_stats": all_results,
                "accuracy_avg": accuracy_avg,
                "accuracy_std_err": accuracy_std_err,
                "num_repeat": self.n_repeat,
            }
        )
        return results

    def load_questions(self) -> List[Dict[str, Any]]:
        # OE_TO_maths_en_COMP is text-only English math competition. We only
        # drop rows without a final_answer (none expected for this subset).
        # Set EVAL_DEBUG_LIMIT env var to truncate dataset for fast smoke tests.
        import os
        ds = load_dataset(self.dataset_name, self.dataset_subset, split="train")
        out = []
        for ex in ds:
            if not ex.get("final_answer"):
                continue
            out.append(dict(ex))
        limit = int(os.environ.get("EVAL_DEBUG_LIMIT", "0") or "0")
        if limit > 0:
            out = out[:limit]
        return out
