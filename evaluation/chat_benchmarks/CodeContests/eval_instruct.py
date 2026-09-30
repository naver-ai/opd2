# Adapted from mlfoundations/evalchemy (Apache-2.0) — the generation/eval loop
# follows evalchemy's chat-benchmark adapters (HMMT/AMC23 template):
#   https://github.com/mlfoundations/evalchemy/tree/main/eval/chat_benchmarks
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""CodeContests chat-benchmark for evalchemy.

deepmind/code_contests on HuggingFace ships a HUGE set of problems with
public/private/generated test cases. We:
  1. Load `deepmind/code_contests` (test split by default).
  2. Prompt the model to produce a Python solution.
  3. Extract the last fenced ``` python block.
  4. Execute it against ALL `public_tests` (input / output pairs).
  5. Score per-problem as: pass_all = (all public test pass).
     Pass@1 is the mean of pass_all across problems.

Sandboxing here is INTENTIONALLY MINIMAL (subprocess + cpu/mem rlimit).
The function is the same primitive style used by SkyThought's APPS handler
(`multiprocessing.Process` with a timeout). For untrusted models, run this
inside an isolated container.

Env vars:
  EVAL_DEBUG_LIMIT  truncate the loaded problems for fast smoke tests.
"""
import json
import logging
import os
import re
import resource
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from datasets import load_dataset

from eval.task import BaseBenchmark

PROMPT = (
    "Solve the following competitive programming problem. Read input from "
    "standard input and write output to standard output. Wrap your final "
    "Python solution in a single ```python ... ``` code block.\n\n"
    "{problem}"
)

_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def _extract_python(text: str) -> str:
    # last NON-empty block: models sometimes close with an empty ```python``` block
    for block in reversed(_FENCE_RE.findall(text)):
        if block.strip():
            return block.strip()
    return ""


def _run_one_test(code: str, stdin: str, timeout_s: int = 5) -> Optional[str]:
    """Execute code with given stdin. Returns stdout or None on failure/timeout."""
    if not code:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        # 256MB AS rlimit via preexec_fn (best-effort, not a real sandbox)
        def _limits():
            try:
                resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
            except Exception:
                pass
        p = subprocess.run(
            [sys.executable, path],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_limits,
            # OpenBLAS reserves per-core buffers at import; without this
            # `import numpy` dies under the 256MB RLIMIT_AS.
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
        return p.stdout if p.returncode == 0 else None
    except Exception:
        return None
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def _outputs_match(actual: Optional[str], expected: str) -> bool:
    if actual is None:
        return False
    a = "\n".join(line.rstrip() for line in actual.strip().splitlines())
    e = "\n".join(line.rstrip() for line in expected.strip().splitlines())
    return a == e


class CodeContestsBenchmark(BaseBenchmark):
    """CodeContests, public-tests evaluation only (fast)."""

    def __init__(
        self,
        dataset_name: str = "deepmind/code_contests",
        split: str = "test",
        max_tests_per_problem: int = 5,
        debug: bool = False,
        max_tokens: int = 32768,
        seed: List[int] = [0, 1234, 1234, 1234],
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(logger=logger, system_instruction=system_instruction)
        self.dataset_name = dataset_name
        self.split = split
        self.max_tests_per_problem = max_tests_per_problem
        self.debug = debug
        self.max_new_tokens = max_tokens
        self.seed = seed
        self.n_repeat = 1

    def load_questions(self) -> List[Dict[str, Any]]:
        ds = load_dataset(self.dataset_name, split=self.split)
        out = []
        for ex in ds:
            tests = ex.get("public_tests") or {}
            inputs = tests.get("input") or []
            outputs = tests.get("output") or []
            if not inputs or len(inputs) != len(outputs):
                continue
            out.append({
                "name": ex.get("name", ""),
                "description": ex.get("description", ""),
                "public_inputs": inputs[: self.max_tests_per_problem],
                "public_outputs": outputs[: self.max_tests_per_problem],
                "difficulty": ex.get("difficulty"),
            })
        limit = int(os.environ.get("EVAL_DEBUG_LIMIT", "0") or "0")
        if limit > 0:
            out = out[:limit]
        return out

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        examples = self.load_questions()
        all_outputs = []
        for i in range(self.n_repeat):
            all_instances = []
            seed = [s + i for s in self.seed]
            for idx, example in enumerate(examples):
                messages = [
                    {"role": "user", "content": PROMPT.format(problem=example["description"])}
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
                            "temperature": 0.2,
                            "seed": seed,
                        },
                    ),
                    idx,
                )
                instance.repeat_idx = i
                instance.metadata = {"problem_id": example["name"]}
                all_instances.append(instance)
            self.logger.info("Generating responses for CodeContests...")
            outputs = self.compute(model, all_instances)
            all_outputs.append(outputs)
        if model.rank != 0:
            return None

        for example, outputs in zip(examples, zip(*all_outputs)):
            example["model_outputs"] = list(outputs)
            example["model_answers"] = [_extract_python(o) for o in outputs]
            example["label"] = []
        return {"examples": examples}

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        if results is None:
            return None
        examples = results["examples"]
        n = len(examples)
        all_results = []
        for i in range(self.n_repeat):
            solved = 0
            for example in examples:
                code = example["model_answers"][i]
                ok = True
                for sin, sout in zip(example["public_inputs"], example["public_outputs"]):
                    if not _outputs_match(_run_one_test(code, sin), sout):
                        ok = False
                        break
                example["label"].append(bool(ok))
                solved += int(ok)
            all_results.append({
                "repetition": i + 1,
                "num_total": n,
                "num_solved": solved,
                "pass_rate": solved / max(n, 1),
            })

        pass_avg = float(np.mean([r["pass_rate"] for r in all_results]))
        results.update({
            "num_total": n,
            "accuracy_avg": pass_avg,
            "run_stats": all_results,
            "num_repeat": self.n_repeat,
        })
        return results
