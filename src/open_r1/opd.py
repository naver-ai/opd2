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

"""
OPD training script for open-r1 (GRPO-based).

Stripped-down OPDPO: per-token reward = (eval_gt - base_gt) where eval is a
frozen teacher model. No perturb, no γ-discount, no top-K, no scale/clip,
no ref-KL surrogate, no advantage normalization, no tokenizer alignment.

Usage:
    accelerate launch --config_file recipes/accelerate_configs/zero2.yaml \
        src/open_r1/opd.py \
        --config recipes/Qwen3-8B/opd/config_open_nvidia_100k.yaml \
        --opd_teacher Qwen/Qwen3-8B \
        --opd_gen_loss_weight 0.1
"""

import logging
import os
import sys

import datasets
import transformers
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import TrlParser, get_peft_config

from open_r1.configs import ModelConfig, OPDConfig, OPDScriptArguments
from open_r1.trainers import OPDTrainer
from open_r1.utils import get_dataset, get_model, get_tokenizer
from open_r1.utils.callbacks import get_callbacks
from open_r1.utils.wandb_logging import init_wandb_training


logger = logging.getLogger(__name__)


def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    if "wandb" in training_args.report_to:
        init_wandb_training(training_args)

    # Load the dataset
    dataset = get_dataset(script_args)

    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer(model_args, training_args)

    ##############
    # Load model
    ##############
    logger.info("*** Loading model ***")
    model = get_model(model_args, training_args)

    ######################
    # Preprocess dataset
    ######################
    conversations_column = script_args.dataset_conversations_column
    prompt_column = script_args.dataset_prompt_column
    solution_column = script_args.dataset_solution_column

    def make_conversation(example):
        """Convert dataset example into prompt + solution format for GRPO."""
        prompt = []
        if training_args.system_prompt is not None:
            prompt.append({"role": "system", "content": training_args.system_prompt})

        if conversations_column and conversations_column in example:
            conv = example[conversations_column]
            question, solution = None, None
            for turn in conv:
                if turn["from"] in ("human", "user"):
                    question = turn["value"]
                elif turn["from"] in ("gpt", "assistant"):
                    solution = turn["value"]
            if question is None or solution is None:
                raise ValueError(
                    f"Could not extract question/solution from conversations: {conv}"
                )
            prompt.append({"role": "user", "content": question})
            return {"prompt": prompt, "solution": solution}
        else:
            if prompt_column not in example:
                raise ValueError(f"Dataset column '{prompt_column}' not found.")
            prompt.append({"role": "user", "content": example[prompt_column]})
            solution = example.get(solution_column, "")
            return {"prompt": prompt, "solution": solution}

    logger.info("*** Preprocessing dataset ***")
    dataset = dataset.map(make_conversation)

    for split in dataset:
        dataset[split] = dataset[split].add_column(
            "question_id", list(range(len(dataset[split])))
        )

    # Keep only fields the trainer actually uses.
    for split in dataset:
        cols_to_remove = [
            c for c in dataset[split].column_names
            if c not in ["prompt", "solution", "question_id"]
        ]
        if cols_to_remove:
            dataset[split] = dataset[split].remove_columns(cols_to_remove)

    ###############################
    # Initialize the OPD trainer
    ###############################
    train_split = script_args.dataset_train_split
    test_split = script_args.dataset_test_split

    trainer = OPDTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset[train_split],
        eval_dataset=(
            dataset[test_split] if training_args.eval_strategy != "no" else None
        ),
        peft_config=get_peft_config(model_args),
        callbacks=get_callbacks(training_args, model_args),
        processing_class=tokenizer,
    )

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    # Preserve the base model's full eos set (e.g. Gemma [<eos>, <end_of_turn>]) —
    # overwriting with tokenizer.eos_token_id flattens the list and breaks stopping
    # at inference. Union instead of replace.
    _orig_eos = trainer.model.generation_config.eos_token_id
    _eos_ids = _orig_eos if isinstance(_orig_eos, list) else ([] if _orig_eos is None else [_orig_eos])
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in _eos_ids:
        _eos_ids = [tokenizer.eos_token_id] + _eos_ids
    trainer.model.generation_config.eos_token_id = _eos_ids if len(_eos_ids) > 1 else _eos_ids[0]
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    kwargs = {
        "dataset_name": script_args.dataset_name,
        "tags": ["open-r1", "opd"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(dataset[test_split])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # Push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((OPDScriptArguments, OPDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
