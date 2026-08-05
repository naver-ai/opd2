# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
#
# (follows the evalchemy chat-benchmark adapter pattern: https://github.com/mlfoundations/evalchemy)

"""Reasoning Gym — Math category wrapper.

Aggregates a representative sample of math-flavored RG datasets (algebra,
arithmetic, geometry, probability subdirs). See _rg_common.py for the base.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _rg_common import RGBenchmarkBase


class RGMathBenchmark(RGBenchmarkBase):
    BENCHMARK_NAME = "RGMath"
    TASK_NAMES = [
        "simple_equations",
        "basic_arithmetic",
        "polynomial_equations",
        "gcd",
        "simple_geometry",
    ]
