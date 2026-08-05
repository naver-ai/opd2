# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
#
# (follows the evalchemy chat-benchmark adapter pattern: https://github.com/mlfoundations/evalchemy)

"""Reasoning Gym — Algorithmic category wrapper."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _rg_common import RGBenchmarkBase


class RGAlgorithmicBenchmark(RGBenchmarkBase):
    BENCHMARK_NAME = "RGAlgorithmic"
    TASK_NAMES = [
        "caesar_cipher",
        "count_primes",
        "letter_counting",
        "group_anagrams",
        "palindrome_generation",
    ]
