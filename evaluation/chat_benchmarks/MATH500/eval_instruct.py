# Adapted from mlfoundations/evalchemy (Apache-2.0):
#   https://github.com/mlfoundations/evalchemy/blob/main/eval/chat_benchmarks/MATH500/eval_instruct.py
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import lm_eval.models
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.tasks.hendrycks_math.utils import is_equiv, last_boxed_only_string, remove_boxed

from eval.task import BaseBenchmark

# Modified version of hendrycks_math with additional instruction to mark the solution with \\boxed
# https://github.com/mlfoundations/evalchemy/blob/e70a45e41cb2ada273d6bb98e75dba303ec31f8b/eval/chat_benchmarks/AMC23/eval_instruct.py#L15
PROMPT = """Problem: {problem}\nMark your solution with \\boxed\nAnswer:"""


class MATH500Benchmark(BaseBenchmark):
    """
    MATH500 Benchmark for evaluating the math reasoning of LLMs.
    Link: https://huggingface.co/datasets/HuggingFaceH4/MATH-500

    Follows the evaluation logic of hendrycks_math answer extraction.

    Forked from the evalchemy upstream so n_repeat actually drives N generations
    (the upstream stored the variable but never looped). Mirrors AIME24's pattern.
    """

    def __init__(
        self,
        data_file: str = "eval/chat_benchmarks/MATH500/data/math500.jsonl",
        debug: bool = False,
        seed: List[int] = [0, 1234, 1234, 1234],
        max_tokens: int = 32768,
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(logger=logger, system_instruction=system_instruction)
        self.data_file = data_file
        self.debug = debug
        self.seed = seed
        self.max_new_tokens = max_tokens
        self.n_repeat = 5  # default; overridden by extended_eval_setting.py patcher

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        examples = self.load_questions()
        all_outputs = []

        for i in range(self.n_repeat):
            all_instances = []
            seed = [s + i for s in self.seed]

            for idx, example in enumerate(examples):
                messages = [
                    {"role": "user", "content": PROMPT.format(problem=example["problem"])},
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
                    "problem_id": str(example.get("id", idx)),
                    "expected_answer": str(example.get("answer", "")),
                }
                all_instances.append(instance)

            self.logger.info(f"Generating responses for MATH500 (repeat {i+1}/{self.n_repeat})...")
            outputs = self.compute(model, all_instances)
            all_outputs.append(outputs)

        if model.rank != 0:
            return None

        for example, outputs in zip(examples, zip(*all_outputs)):
            example["model_outputs"] = list(outputs)
            example["model_answers"] = [self.extract_answer(o) for o in outputs]

        return {"examples": examples}

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        if results is None:
            return None

        examples = results["examples"]
        num_questions = len(examples)

        all_results = []
        for i in range(self.n_repeat):
            solved = sum(
                is_equiv(str(example["answer"]), str(example["model_answers"][i]))
                for example in examples
            )
            all_results.append(
                {
                    "repetition": i + 1,
                    "num_total": num_questions,
                    "num_solved": solved,
                    "accuracy": solved / num_questions,
                }
            )

        solved_avg = float(np.mean([r["num_solved"] for r in all_results]))
        accuracy_avg = float(np.mean([r["accuracy"] for r in all_results]))
        accuracy_std_err = float(np.std([r["accuracy"] for r in all_results])) / float(np.sqrt(self.n_repeat))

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

    def load_questions(self) -> List[Dict[str, str]]:
        with open(self.data_file, "r") as f:
            questions = [json.loads(x) for x in f]
        self.logger.info(f"Loaded {len(questions)} questions from {self.data_file}")
        return questions

    def extract_answer(self, output: str) -> str:
        try:
            answer = remove_boxed(last_boxed_only_string(output))
            return answer
        except Exception:
            return ""
