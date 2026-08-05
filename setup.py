# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Adapted from https://github.com/huggingface/open-r1 (stripped down to the
# OPD / ExOPD / OPD2 trainers).
#
# Modified by NAVER Corp., for On-Policy Delta Distillation additions
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

import re

from setuptools import find_packages, setup


# IMPORTANT: every range below is chosen to be ALREADY SATISFIED by the pins in
# docker/Dockerfile_open-r1_vllm012 (Qwen3 training image: torch 2.9, vLLM 0.12,
# trl 1.4, transformers 4.57.6). Inside that image `pip install -e .` is a no-op
# apart from this package itself — it must never up/downgrade the image stack.
# Keep the two in sync when bumping the Dockerfile.
#   * vllm is intentionally NOT declared (managed by the Docker image).
#   * In the Gemma4 image (torch 2.11 / transformers 5.12) these ranges do NOT
#     hold — install there with `pip install --no-deps -e .`.
_deps = [
    "accelerate>=1.11.0",
    "bitsandbytes>=0.43.0",
    "datasets>=3.2.0",
    "deepspeed>=0.18.0",
    "hf_transfer>=0.1.4",
    "huggingface-hub[cli,hf_xet]>=0.30.2,<1.0",
    "packaging>=23.0",
    "safetensors>=0.3.3",
    "sentencepiece>=0.1.99",
    "torch>=2.9.0,<2.10.0",
    "transformers>=4.57.0,<4.58.0",
    "trl>=0.25.0",
    "wandb>=0.19.1",
]

deps = {b: a for a, b in (re.findall(r"^(([^!=<>~ \[\]]+)(?:\[[^\]]+\])?(?:[!=<>~ ].*)?$)", x)[0] for x in _deps)}

install_requires = [deps[k] for k in deps]

setup(
    name="opd2",
    version="0.1.0",
    description="On-Policy Delta Distillation (OPD / ExOPD / OPD2) trainers built on trl's GRPOTrainer",
    long_description=open("README.md", "r", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    keywords="llm distillation reinforcement-learning reasoning",
    license="Apache",
    package_dir={"": "src"},
    packages=find_packages("src"),
    zip_safe=False,
    python_requires=">=3.10.9",
    install_requires=install_requires,
)
