# coding=utf-8
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
#
# Original: https://github.com/huggingface/open-r1

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import transformers
import trl


@dataclass


@dataclass
class DatasetConfig:
    """Configuration for a dataset in a mixture."""

    id: str
    config: Optional[str] = None
    split: str = "train"
    columns: Optional[list[str]] = None
    weight: Optional[float] = None


@dataclass
class DatasetMixtureConfig:
    """Configuration for a mixture of datasets."""

    datasets: list[DatasetConfig]
    seed: int = 0
    test_split_size: Optional[float] = None


@dataclass
class ScriptArguments(trl.ScriptArguments):
    """
    Extended version of ScriptArguments with support for dataset mixtures.

    Args:
        dataset_mixture (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
            Configuration for creating dataset mixtures with advanced options.
            Format:
              dataset_mixture:
                datasets:
                  - id: dataset_id1
                    config: config_name
                    columns:
                      - col1
                      - col2
                    weight: 0.5
                  - id: dataset_id2
                    config: config_name
                    columns:
                      - col1
                      - col2
                    weight: 0.5
                seed: 42
                test_split_size: 0.1
    """

    # Override the dataset_name to make it optional
    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "Dataset name. Can be omitted if using dataset_mixture."}
    )
    dataset_mixture: Optional[dict[str, Any]] = field(
        default=None,
        metadata={"help": "Configuration for creating dataset mixtures with advanced options like shuffling."},
    )

    def __post_init__(self):
        if self.dataset_name is None and self.dataset_mixture is None:
            raise ValueError("Either `dataset_name` or `dataset_mixture` must be provided")

        if self.dataset_mixture is not None:
            if not isinstance(self.dataset_mixture, dict) or "datasets" not in self.dataset_mixture:
                raise ValueError(
                    "dataset_mixture must be a dictionary with a 'datasets' key. "
                    "Expected format: {'datasets': [...], 'seed': int}"
                )

            datasets_list = []
            datasets_data = self.dataset_mixture.get("datasets", [])

            if isinstance(datasets_data, list):
                for dataset_config in datasets_data:
                    datasets_list.append(
                        DatasetConfig(
                            id=dataset_config.get("id"),
                            config=dataset_config.get("config"),
                            split=dataset_config.get("split", "train"),
                            columns=dataset_config.get("columns"),
                            weight=dataset_config.get("weight", 1.0),
                        )
                    )
            else:
                raise ValueError("'datasets' must be a list of dataset configurations")

            self.dataset_mixture = DatasetMixtureConfig(
                datasets=datasets_list,
                seed=self.dataset_mixture.get("seed", 0),
                test_split_size=self.dataset_mixture.get("test_split_size", None),
            )

            # Check that column names are consistent across all dataset configs
            columns_sets = [set(dataset.columns) for dataset in datasets_list if dataset.columns is not None]
            if columns_sets:
                first_columns = columns_sets[0]
                if not all(columns == first_columns for columns in columns_sets):
                    raise ValueError(
                        "Column names must be consistent across all dataset configurations in a mixture. "
                        f"Found different column sets: {[list(cols) for cols in columns_sets]}"
                    )


@dataclass
class ModelConfig(trl.ModelConfig):
    """Local override: keep `torch_dtype` as a deprecated alias of trl's `dtype`."""

    torch_dtype: Optional[str] = field(
        default=None,
        metadata={"help": "Deprecated alias for `dtype` (trl renamed in 1.4). Auto-copied to `dtype` if set."},
    )

    def __post_init__(self):
        if self.torch_dtype is not None and self.dtype is None:
            self.dtype = self.torch_dtype
        super().__post_init__()


@dataclass
class GRPOConfig(trl.GRPOConfig):
    """
    args for callbacks, benchmarks etc
    """

    max_prompt_length: Optional[int] = field(
        default=None,
        metadata={"help": "Deprecated/ignored in trl>=1.4. Kept so existing recipes/CLI flags still parse."},
    )
    benchmarks: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "The benchmarks to run after training."},
    )
    callbacks: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "The callbacks to run during training."},
    )
    chat_template: Optional[str] = field(default=None, metadata={"help": "The chat template to use."})
    hub_model_revision: Optional[str] = field(
        default="main", metadata={"help": "The Hub model branch to push the model to."}
    )
    num_completions_to_print: int = field(default=0, metadata={"help": "Number of completions to print."})
    overwrite_hub_revision: bool = field(default=False, metadata={"help": "Whether to overwrite the Hub revision."})
    push_to_hub_revision: bool = field(default=False, metadata={"help": "Whether to push to a Hub revision/branch."})
    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "The optional system prompt to use."},
    )
    wandb_log_unique_prompts: bool = field(
        default=True,
        metadata={
            "help": ("Whether to log the unique prompts to wandb. This will create a new run for each unique prompt.")
        },
    )
    wandb_entity: Optional[str] = field(
        default=None,
        metadata={"help": ("The entity to store runs under.")},
    )
    wandb_project: Optional[str] = field(
        default=None,
        metadata={"help": ("The project to store runs under.")},
    )
    wandb_run_group: Optional[str] = field(
        default=None,
        metadata={"help": ("The group to store runs under.")},
    )


@dataclass
class OPDConfig(GRPOConfig):
    """
    Configuration for OPD training: stripped-down OPDPO with only the core
    teacher-vs-student log-prob-diff signal (rewards_type=0), no perturb,
    no γ-discount, no top-K, no scale/clip, no ref-KL surrogate,
    no percentile-clamp, no advantage normalization.

    Uses `self.temperature` for reward forward (decoupled from rollout temperature).
    """

    def __post_init__(self):
        # GRPO enforces num_generations >= 2; OPD's signal is per-token, group
        # statistics not required — allow 1 by spoofing the parent check.
        _n_gen = self.num_generations
        if _n_gen is not None and _n_gen < 2:
            self.num_generations = 2
            super().__post_init__()
            self.num_generations = _n_gen
        else:
            super().__post_init__()

    opd_gen_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Multiplier applied to advantages (= rewards) before they enter the loss."},
    )
    opd_rewards_bias: float = field(
        default=0.0,
        metadata={"help": "Constant subtracted from the per-token signal in OPD and ExOPD: "
                  "per_token_signal = (...) − opd_rewards_bias. 0.0 (default): no bias."},
    )
    opd_teacher: str = field(
        default="",
        metadata={
            "help": "Required: HF model id/path for the teacher model loaded alongside the "
                    "policy and used to compute the per-token reward signal "
                    "(eval_gt - base_gt) - E_base[eval_logp - base_logp]. Frozen, eval mode."
        },
    )
    opd_teacher_zero3: bool = field(
        default=False,
        metadata={
            "help": "Force the teacher model to ZeRO-3 partitioning even when the main "
                    "accelerator runs at ZeRO ≤ 2. Ignored for FP8-quantized teachers."
        },
    )
    opd_debug: bool = field(
        default=False,
        metadata={"help": "Enable debug logging of reward computation."},
    )
    opd_logit_fp32: bool = field(
        default=False,
        metadata={"help": "Upcast logits to fp32 in _get_per_token_logps before log-softmax."},
    )
    opd_no_think_mode: bool = field(
        default=False,
        metadata={"help": "Patch the Qwen-family chat_template so rollouts skip thinking "
                  "(assistant generation prompt emits empty `<think>\\n\\n</think>\\n\\n`)."},
    )
    opd_no_think_teacher: bool = field(
        default=False,
        metadata={"help": "Sub-option of opd_no_think_mode: treat the teacher as a natively "
                  "no-think model. The teacher prompt drops the trailing "
                  "`<think>\\n\\n</think>\\n\\n` block (completion is attached right at the "
                  "assistant turn opening); the student prompt keeps the empty think block. "
                  "Has no effect when opd_no_think_mode is False."},
    )
    opd_teacher_template: bool = field(
        default=False,
        metadata={"help": "Render the TEACHER (and teacher_base for ExOPD) prompt with the "
                  "teacher tokenizer's own chat_template instead of reusing the "
                  "student-rendered prompt text. Needed when student/teacher templates "
                  "differ (e.g. Gemma4: 31B-it closes an empty "
                  "`<|channel>thought\\n<channel|>` in its default no-think generation "
                  "prompt while E4B does not — without this the teacher scores at a "
                  "thought-channel position and distills think-style behavior into the "
                  "student). Qwen runs keep this False. Takes precedence over "
                  "opd_no_think_teacher when both are set. Assumes student/teacher share "
                  "the same vocab (same model family)."},
    )
    opd_only_think_mode: bool = field(
        default=False,
        metadata={"help": "Patch the Qwen-family chat_template so the assistant generation "
                  "prompt always opens a thinking block with `<think>\\n` (open only, NO "
                  "closing tag), forcing rollouts into thinking mode — matching natively "
                  "thinking models like Qwen/Qwen3-4B-Thinking-2507. Mutually exclusive with "
                  "opd_no_think_mode."},
    )
    opd_skip_kl_thres: float = field(
        default=1.0,
        metadata={"help": "Skip the optimizer step when the per-token KL averaged across "
                  "microbatches and all-reduced across ranks exceeds this threshold. "
                  "Negative or 0 disables. Only effective when self.beta != 0."},
    )


@dataclass
class OPDScriptArguments(ScriptArguments):
    """Script arguments for the OPD training script."""

    dataset_prompt_column: str = field(
        default="problem",
        metadata={"help": "Column name for the problem/question."},
    )
    dataset_solution_column: str = field(
        default="solution",
        metadata={"help": "Column name for the full solution (including <think>...</think> reasoning)."},
    )
    dataset_conversations_column: Optional[str] = field(
        default=None,
        metadata={"help": "Column name for sharegpt-style conversations (overrides prompt/solution columns). "
                  "Each entry should be a list of dicts with 'from' and 'value' keys."},
    )


@dataclass
class ExOPDConfig(OPDConfig):
    """
    Configuration for ExOPD training: OPD with an additional teacher_base model.

    Per-token reward at sampled token gt:
        per_token_signal = lambda * (eval_logp - teacher_base_logp)
                                 - (base_logp - teacher_base_logp)

    where:
      - eval_logp = teacher's log P(gt | prompt + completion[<t])
      - base_logp = student's log P(gt | prompt + completion[<t])
      - teacher_base_logp = teacher_base's log P(gt | prompt + completion[<t])
    """

    exopd_teacher_base: str = field(
        default="",
        metadata={
            "help": "Required: HF model id/path for the teacher_base model (the model "
                    "that the teacher was fine-tuned from). Used to de-bias the "
                    "teacher-vs-student log-prob diff in the per-token reward."
        },
    )
    exopd_lambda: float = field(
        default=1.25,
        metadata={
            "help": "Weight on the teacher-vs-teacher_base log-prob diff in the per-token "
                    "reward. Default 1.25. lambda=1 recovers (eval_logp - base_logp) of OPD "
                    "exactly; lambda>1 amplifies the teacher's specialization signal."
        },
    )


@dataclass
class ExOPDScriptArguments(OPDScriptArguments):
    """Script arguments for the ExOPD training script."""


@dataclass
class OPD2Config(OPDConfig):
    """
    Configuration for OPD2 training: OPD with the OPDPO v68 signal
    (rewards_type=18 + pre_centering) hardwired.

    Per-token reward at sampled token gt (pre_centering always on, mean_ratio ≡ 1):
        signal = (eval_gt - tb_gt) - (E_base[eval_logp] - E_base[tb_logp])
        d_base = (eval_gt - base_gt) - (E_base[eval_logp] - E_base[base_logp])
        per_token_signal = 0 where signal · d_base < 0, else signal

    All opd_* flags (no_think/only_think, teacher template, gen_loss_weight,
    rewards_bias, teacher_zero3, ...) apply unchanged.
    """

    opd2_teacher_base: str = field(
        default="",
        metadata={
            "help": "Required: HF model id/path for the teacher_base model (the model "
                    "that the teacher was fine-tuned from). Supplies tb_gt / E_base[tb] "
                    "in the type-18 signal and its directional gate."
        },
    )
    opd2_rewards_top_k: int = field(
        default=1024,
        metadata={
            "help": "Restrict the E_base[·] mean corrections (over vocab) to the student's "
                    "top-K columns + the gt token, like opdpo_rewards_top_k. base_prob outside "
                    "the student's top-K is ≈0 so the truncation is near-lossless (K=1024 "
                    "canonical). <= 0 uses the full vocab (heavier [1,T,V] survivors)."
        },
    )


@dataclass
class OPD2ScriptArguments(OPDScriptArguments):
    """Script arguments for the OPD2 training script."""
