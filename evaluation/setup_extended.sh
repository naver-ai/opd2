#!/bin/bash
# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# setup_extended.sh — pre-eval setup for extended benchmarks.
#
# In the vllm012-eval2 image, evalchemy / lm-eval / antlr4 / reasoning-gym /
# datasets pin are all baked in. So this script is now a thin wrapper: it
# copies the locally-customized chat_benchmarks (CodeContests, OlympiadBench,
# RGMath / RGAlgorithmic, SuperGPQA, SciBench, MATH500 fork, _rg_common.py) on top of the
# upstream evalchemy install. Idempotent — safe to re-run.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [extended setup] start ==="

SRC_BENCH="${SCRIPT_DIR}/chat_benchmarks"
DST_BENCH="/workspace/evalchemy/eval/chat_benchmarks"
if [[ -d "${SRC_BENCH}" && -d "${DST_BENCH}" ]]; then
  cp -r "${SRC_BENCH}"/* "${DST_BENCH}/"
  echo "[setup] copied custom chat_benchmarks -> ${DST_BENCH}/"
else
  echo "[setup][WARN] missing ${SRC_BENCH} or ${DST_BENCH}; skipping copy"
fi

echo "=== [extended setup] done ==="
