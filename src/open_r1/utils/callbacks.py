# Adapted from huggingface/open-r1 (Apache-2.0):
#   https://github.com/huggingface/open-r1/blob/main/src/open_r1/utils/callbacks.py
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

from typing import List

from transformers import TrainerCallback


# Registry kept for the `callbacks:` recipe key; OPD/ExOPD/OPD2 runs use none by default.
CALLBACKS: dict = {}


def get_callbacks(train_config, model_config) -> List[TrainerCallback]:
    callbacks = []
    for callback_name in train_config.callbacks:
        if callback_name not in CALLBACKS:
            raise ValueError(f"Callback {callback_name} not found in CALLBACKS.")
        callbacks.append(CALLBACKS[callback_name](model_config))

    return callbacks
