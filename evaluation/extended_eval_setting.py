#!/usr/bin/env python3
# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
"""Extended evaluation settings.

Patches `n_repeat` in evalchemy benchmarks that need more averaging than
their file default. Mirrors `eval_setting.py` but targets the EXTENDED set
(MATH500 + the four added benchmarks).

Run before launching evalchemy when using `eval_extended.sh` for these tasks.

Targets:    /workspace/evalchemy/eval/chat_benchmarks/{NAME}/eval_instruct.py
Helper:     /workspace/evalchemy/eval/chat_benchmarks/_rg_common.py  (RG base)
"""

import glob
import os
import re

BENCHMARKS_DIR = "/workspace/evalchemy/eval/chat_benchmarks"
LM_EVAL_TASKS_DIR = (
    "/opt/venv/lib/python3.12/site-packages/lm_eval/tasks"
)

# evalchemy chat_benchmarks. GPQADiamond / LiveCodeBenchv5 are intentionally
# NOT touched here — they belong to `eval_setting.py` (screening config) and
# run at their file defaults (3 / 3) under `eval_extended.sh`.
#
# Time-budget target: 3 reps minimum, ≤ ~6h per task at q4b_learn ceiling.
N_REPEAT = {
    "AIME24":         16,   # ↑ from file default 10 — tighter avg on a 30-Q set
    "AIME25":         16,
    "MATH500":         10,
    "GPQADiamond":    10,   # ↑ from default 3 — 3-rep std too noisy (range 0.5~6.6pp)
    "OlympiadBench":   3,
    "CodeContests":    3,
    "CodeForces":      3,
    "HumanEvalPlus":   3,
    "IFEval":          3,
    "RGMath":          3,
    "RGAlgorithmic":   3,
    "RGCognition":     3,
    "RGLogic":         3,
    "SciBench":        3,
    "SuperGPQA":       3,
    # MMLUPro intentionally omitted (no `self.n_repeat` in upstream → 1 run).
}

# lm_eval registry tasks. `patch_lm_eval_repeats` (a) sets `repeats: N` in the
# task yaml and (b) flips `do_sample: false / temperature: 0` → sampling so
# the N copies aren't just N identical greedy generations.
LM_EVAL_REPEATS = {
    "minerva_math": 3,
}

# BBH (lm_eval, cot_fewshot variant) needs a separate patcher because its
# 23 sub-task yamls share one template, and we additionally need to (a) drop
# the "\n\n" stop sequence that truncates chat reasoning mid-trace, and
# (b) replace the narrow `the answer is X` regex with a chat-friendly one.
BBH_REPEATS = 3

# SkyThought CLI takes `--n N` (number of samples per problem). SkyThought
# yamls don't carry that field, so eval_extended.sh hard-codes the value in
# the `is_sky` branch. This dict is the documented source of truth — keep the
# branch in sync if you change anything here.
SKYTHOUGHT_N_SAMPLES = {
    "apps": 1,
    "taco": 1,
}

# Lift the cramped `max_tokens` defaults so reasoning models aren't truncated.
# IFEval (short instruction-following) intentionally stays at its file default
# (512); only HumanEvalPlus is lifted.
MAX_TOKENS = {
    "HumanEvalPlus": 32768,
}


def patch_file(filepath: str, n_repeat: int, label: str) -> bool:
    if not os.path.exists(filepath):
        print(f"[WARN] {filepath} not found, skipping {label}")
        return False

    with open(filepath, "r") as f:
        content = f.read()

    new_content, count = re.subn(
        r"self\.n_repeat\s*=\s*\d+",
        f"self.n_repeat = {n_repeat}",
        content,
    )

    if count == 0:
        # No explicit assignment in this file. Two sub-cases:
        # 1) RG subclasses — they inherit from RGBenchmarkBase (_rg_common.py)
        #    and never define their own __init__; the base already set n_repeat,
        #    so nothing to do here. Detect by import.
        if "_rg_common" in content or "RGBenchmarkBase" in content:
            print(f"[OK] {label}: inherits n_repeat from RGBenchmarkBase (_rg_common.py)")
            return True
        # 2) Otherwise inject after super().__init__(...) line.
        new_content, inj_count = re.subn(
            r"(super\(\)\.__init__\(logger=logger, system_instruction=system_instruction\))",
            rf"\1\n        self.n_repeat = {n_repeat}",
            content,
            count=1,
        )
        if inj_count == 0:
            print(f"[WARN] could not find anchor in {label}/eval_instruct.py")
            return False

    with open(filepath, "w") as f:
        f.write(new_content)
    print(f"[OK] {label}: n_repeat = {n_repeat}")
    return True


def patch_benchmark(name: str, n_repeat: int):
    filepath = os.path.join(BENCHMARKS_DIR, name, "eval_instruct.py")
    return patch_file(filepath, n_repeat, name)


def patch_rg_common(n_repeat: int):
    """RG benchmarks inherit from _rg_common.RGBenchmarkBase. Patch the base
    so all four RG wrappers pick up the new default in one place (in addition
    to per-subclass patches above)."""
    filepath = os.path.join(BENCHMARKS_DIR, "_rg_common.py")
    return patch_file(filepath, n_repeat, "_rg_common")


# --- vLLM 0.12 compatibility: TokensPrompt API patch -----------------------
# venv (Python 3.12 / vLLM 0.12) build only. The Etash lm-eval fork still calls
# `LLM.generate(prompt_token_ids=...)` which was removed in vLLM 0.10+;
# generation throws `TypeError: ... unexpected keyword argument 'prompt_token_ids'`.
# We rewrite the two call sites to wrap each token-id list in a TokensPrompt.
_LM_EVAL_VLLM_CANDIDATES = [
    "/opt/venv/lib/python3.12/site-packages/lm_eval/models/vllm_causallms.py",
]
_VLLM_PROMPT_MARKER = "# extended_eval_setting: vllm_tokens_prompt"
_VLLM_PROMPT_IMPORT = (
    f"{_VLLM_PROMPT_MARKER}\n"
    "try:\n"
    "    from vllm import TokensPrompt as _TokensPrompt  # vLLM>=0.10\n"
    "except Exception:\n"
    "    _TokensPrompt = None\n"
)


def patch_lm_eval_vllm_token_prompt() -> bool:
    """Replace `prompt_token_ids=requests` with `prompts=[TokensPrompt(...) ...]`
    in lm_eval's vllm adapter. The vllm012-eval2 image already applies an
    equivalent rewrite at build time (under a different marker); this function
    is now a runtime fallback for environments where the image patch didn't
    run (older images, manual installs)."""
    target = next((p for p in _LM_EVAL_VLLM_CANDIDATES if os.path.exists(p)), None)
    if not target:
        return False
    with open(target, "r") as f:
        head = f.read(4096)
    # Either marker means a TokensPrompt rewrite is already in place.
    if "_TokensPrompt(prompt_token_ids=" in head or "vllm_0_12_tokens_prompt" in head:
        print("[OK] lm_eval vllm_causallms: TokensPrompt patch already applied")
        return True
    with open(target, "r") as f:
        content = f.read()
    if _VLLM_PROMPT_MARKER in content:
        print("[OK] lm_eval vllm_causallms: TokensPrompt patch already applied")
        return True
    # 1) inject helper import once near the top of the file
    new = content
    new, n_imp = re.subn(
        r"(^import [^\n]+\n)+",
        lambda m: m.group(0) + _VLLM_PROMPT_IMPORT + "\n",
        new,
        count=1,
        flags=re.MULTILINE,
    )
    if n_imp == 0:
        # Fallback: prepend.
        new = _VLLM_PROMPT_IMPORT + "\n" + new
    # 2) rewrite both call sites. `requests` is List[List[int]] here.
    new, n_sub = re.subn(
        r"prompt_token_ids\s*=\s*requests\b",
        "prompts=[_TokensPrompt(prompt_token_ids=_r) for _r in requests]",
        new,
    )
    if n_sub == 0:
        print("[WARN] lm_eval vllm_causallms: no `prompt_token_ids=requests` call site found")
        return False
    with open(target, "w") as f:
        f.write(new)
    print(f"[OK] lm_eval vllm_causallms: rewrote {n_sub} call site(s) to TokensPrompt")
    return True


_INT_MAX_STR_MARKER = "# extended_eval_setting: int_max_str_digits"
_INT_MAX_STR_BLOCK = (
    f"\n{_INT_MAX_STR_MARKER}\n"
    "import sys as _sys_extended\n"
    "if hasattr(_sys_extended, 'set_int_max_str_digits'):\n"
    "    _sys_extended.set_int_max_str_digits(0)\n"
)


def patch_int_max_str_digits() -> bool:
    """Inject `sys.set_int_max_str_digits(0)` at the top of eval.py. Python
    3.10.7+ caps str(huge_int) at 4300 digits, which crashes results JSON
    serialization when a model emits very large integers."""
    filepath = os.path.join(os.path.dirname(BENCHMARKS_DIR), "eval.py")
    if not os.path.exists(filepath):
        print(f"[WARN] {filepath} not found, skipping int_max_str patch")
        return False
    with open(filepath, "r") as f:
        content = f.read()
    if _INT_MAX_STR_MARKER in content:
        print("[OK] eval.py: int_max_str_digits patch already present")
        return True
    # Insert right after the first `import sys` block (top of file).
    new_content, c = re.subn(
        r"(^import sys\n)",
        rf"\1{_INT_MAX_STR_BLOCK}",
        content,
        count=1,
        flags=re.MULTILINE,
    )
    if c == 0:
        # Fallback: prepend to file.
        new_content = _INT_MAX_STR_BLOCK + content
    with open(filepath, "w") as f:
        f.write(new_content)
    print("[OK] eval.py: int_max_str_digits patch applied")
    return True


_MINERVA_UTILS_PATH = (
    "/opt/venv/lib/python3.12/site-packages/"
    "lm_eval/tasks/minerva_math/utils.py"
)
_MINERVA_MARKER = "# extended_eval_setting: robust_extractor"
_MINERVA_REPLACEMENT = '''def get_unnormalized_answer(text):
    ''' + _MINERVA_MARKER + '''
    INVALID_ANSWER = "[invalidanswer]"
    if not isinstance(text, str) or not text:
        return INVALID_ANSWER
    # 1) \\\\boxed{...} — what most reasoning chat models produce
    m = re.findall(r"\\\\boxed\\{((?:[^{}]|\\{[^{}]*\\})+)\\}", text)
    if m:
        return m[-1].strip()
    # 2) Original Minerva canonical format (preserved as fallback)
    text2 = text + "I hope it is correct."
    m2 = re.search(
        r"Final Answer: The final answer is(.*?). I hope it is correct.",
        text2,
    )
    if m2:
        return m2.group(1).strip()
    # 3) "Final answer: X" / "The answer is X"
    m = re.findall(
        r"(?:final\\s+answer|the\\s+answer\\s+is|answer)[\\s:=]*([^\\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m[-1].strip().rstrip(".")
    # 4) Last non-empty line
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line:
            return line
    return INVALID_ANSWER
'''


def patch_minerva_extractor() -> bool:
    """lm_eval's minerva_math `get_unnormalized_answer` only matches the exact
    canonical "Final Answer: ... I hope it is correct." Chat-templated reasoning
    models almost never produce that string, so virtually every sample maps to
    [invalidanswer] and the task scores ~0. Replace the function with a robust
    extractor (boxed-first, with multiple fallbacks)."""
    if not os.path.exists(_MINERVA_UTILS_PATH):
        print(f"[WARN] {_MINERVA_UTILS_PATH} not found, skipping minerva extractor patch")
        return False
    with open(_MINERVA_UTILS_PATH, "r") as f:
        content = f.read()
    if _MINERVA_MARKER in content:
        print("[OK] minerva_math: extractor patch already applied")
        return True
    # Use a lambda for the replacement so backslash sequences (\s, \\, etc.) in
    # _MINERVA_REPLACEMENT are passed through literally rather than reinterpreted
    # by re as backreferences.
    new_content, c = re.subn(
        r"def get_unnormalized_answer\(text:[^\)]*\) -> str:\n(?:    .*\n)+",
        lambda m: _MINERVA_REPLACEMENT,
        content,
        count=1,
    )
    if c == 0:
        print("[WARN] minerva_math: could not locate get_unnormalized_answer")
        return False
    with open(_MINERVA_UTILS_PATH, "w") as f:
        f.write(new_content)
    print("[OK] minerva_math: extractor patched (boxed-first, with fallbacks)")
    return True


_BBH_TEMPLATE = (
    "/opt/venv/lib/python3.12/site-packages/lm_eval/tasks/bbh/cot_fewshot/"
    "_cot_fewshot_template_yaml"
)
_BBH_MARKER = "# extended_eval_setting: bbh_chat_friendly"


def patch_bbh() -> bool:
    """BBH cot_fewshot template patch for chat-templated reasoning models:

    (1) drop `\\n\\n` from `generation_kwargs.until` — chat models break their
        trace into paragraphs, so the default stop sequence truncates the
        response before it reaches the answer.
    (2) replace the narrow `(?<=the answer is )(.*)(?=.)` regex with a more
        tolerant one that also catches `\\boxed{X}` and `Final answer: X`.
    (3) set `repeats: BBH_REPEATS` so we average across N runs.
    (4) flip `do_sample: false / temperature: 0.0` → sampling so N runs
        actually differ.

    Idempotent (marker-guarded). Patches a single file; the 23 sub-task yamls
    inherit via `include: _cot_fewshot_template_yaml`.
    """
    if not os.path.exists(_BBH_TEMPLATE):
        print(f"[WARN] {_BBH_TEMPLATE} not found, skipping BBH patch")
        return False
    with open(_BBH_TEMPLATE) as f:
        src = f.read()
    new = src

    # (1) drop \n\n stop sequence (chat models break into paragraphs)
    new = re.sub(r'    - "\\n\\n"\n', "", new, count=1)

    # (2) chat-friendly answer extractor. Strips common chat wrappers:
    #     - \boxed{...}                          → captures inside
    #     - \boxed{\text{...}}                   → also strips \text{}
    #     - "the answer is X" / "Answer: X"      → captures up to . or }
    # Then a tighter character class drops trailing **, $$, whitespace.
    # Only applied if the marker isn't already present (filter block patched).
    if _BBH_MARKER not in new:
        new_filter = (
            "    " + _BBH_MARKER + "\n"
            '    filter:\n'
            '      - function: "regex"\n'
            "        regex_pattern: '(?:\\\\boxed\\{(?:\\\\text\\{)?|(?:[Tt]he\\s+[Aa]nswer\\s+is|[Aa]nswer:)\\s*\\**)\\s*\\**\\s*([A-Za-z0-9_+\\-./ ]+)'\n"
            '      - function: "take_first"\n'
        )
        new, c = re.subn(
            r'    filter:\n'
            r'      - function: "regex"\n'
            r"        regex_pattern: ['\"][^\n]+['\"]\n"
            r'      - function: "take_first"\n',
            lambda _: new_filter,
            new, count=1,
        )
        if c == 0:
            print("[WARN] BBH template: filter block not found")
            return False

    # (3) repeats — append if missing, replace if present.
    if re.search(r"^repeats:\s*\d+", new, re.MULTILINE):
        new = re.sub(r"^repeats:\s*\d+", f"repeats: {BBH_REPEATS}", new, flags=re.MULTILINE)
    else:
        new = new.rstrip() + f"\nrepeats: {BBH_REPEATS}\n"

    # (4) enable sampling so the N copies actually differ.
    new = re.sub(r"^(\s*)do_sample:\s*false\b", r"\1do_sample: true", new, flags=re.MULTILINE)
    new = re.sub(r"^(\s*)temperature:\s*0(?:\.0)?\s*$", r"\1temperature: 0.7", new, flags=re.MULTILINE)

    # (5) lift max_gen_toks (default 1024 is too tight for chat reasoning; EOS
    # token still terminates generation naturally so the higher cap is just
    # an upper bound).
    new = re.sub(r"^(\s*)max_gen_toks:\s*\d+", r"\g<1>max_gen_toks: 32768", new, flags=re.MULTILINE)

    if new != src:
        with open(_BBH_TEMPLATE, "w") as f:
            f.write(new)
        print(f"[OK] BBH template: patched (chat-friendly regex, repeats={BBH_REPEATS}, sampling enabled)")
    else:
        print("[OK] BBH template: already fully patched")
    return True


def patch_hmmt_none_safe() -> bool:
    """HMMT eval_instruct.py crashes when matharena.parser returns None (model
    output not parseable). `check_answers` then returns None, and `solved +=
    is_correct` raises TypeError. Coerce to bool first."""
    filepath = os.path.join(BENCHMARKS_DIR, "HMMT", "eval_instruct.py")
    if not os.path.exists(filepath):
        print(f"[WARN] {filepath} not found, skipping HMMT none-safe patch")
        return False
    with open(filepath, "r") as f:
        content = f.read()
    new_content, c = re.subn(
        r"solved \+= is_correct\b",
        "solved += int(bool(is_correct))",
        content,
    )
    if c == 0:
        # Already patched (or upstream changed) — idempotent: not an error.
        if "solved += int(bool(is_correct))" in content:
            print("[OK] HMMT: none-safe patch already applied")
            return True
        print("[WARN] HMMT: `solved += is_correct` line not found")
        return False
    with open(filepath, "w") as f:
        f.write(new_content)
    print("[OK] HMMT: none-safe patch applied (solved += int(bool(is_correct)))")
    return True


def patch_lm_eval_repeats(task_group: str, n_repeat: int) -> bool:
    """Set `repeats: N` in every lm_eval task yaml matching `{group}*.yaml`.

    `minerva_math` is a task GROUP that aggregates 7 sub-topic tasks
    (minerva_math_algebra.yaml, ..._geometry.yaml, etc). Patching each yaml
    individually is the only knob: lm_eval's `repeats` field, if present in
    the task config, controls per-sample repetition (matches `n_repeat`
    semantics in evalchemy). Idempotent.

    ALSO patches `generation_kwargs` to enable sampling — without this, the
    upstream yamls set `do_sample: false, temperature: 0` (greedy), so even
    with repeats > 1 every run produces the SAME output and the average
    score is unchanged.
    """
    task_dir = os.path.join(LM_EVAL_TASKS_DIR, task_group)
    if not os.path.isdir(task_dir):
        print(f"[WARN] lm_eval task dir not found: {task_dir}; skipping {task_group}")
        return False
    files = sorted(glob.glob(os.path.join(task_dir, f"{task_group}*.yaml")))
    if not files:
        print(f"[WARN] no yamls under {task_dir}")
        return False
    patched = 0
    sampling_patched = 0
    for f in files:
        with open(f) as fp:
            content = fp.read()
        new, c = re.subn(
            r"^repeats:\s*\d+",
            f"repeats: {n_repeat}",
            content,
            flags=re.MULTILINE,
        )
        if c == 0:
            # No `repeats:` line yet — append at file end (top-level key).
            new = content.rstrip() + f"\nrepeats: {n_repeat}\n"
        # Enable sampling so repeats > 1 isn't just N copies of one greedy run.
        new2, sc1 = re.subn(r"^(\s*)do_sample:\s*false\b", r"\1do_sample: true", new, flags=re.MULTILINE)
        new3, sc2 = re.subn(r"^(\s*)temperature:\s*0(?:\.0)?\s*$", r"\1temperature: 0.7", new2, flags=re.MULTILINE)
        if sc1 or sc2:
            sampling_patched += 1
        new = new3
        if new != content:
            with open(f, "w") as fp:
                fp.write(new)
            patched += 1
    print(
        f"[OK] lm_eval/{task_group}: repeats = {n_repeat} ({patched}/{len(files)} yamls); "
        f"sampling enabled ({sampling_patched}/{len(files)})"
    )
    return True


def patch_max_tokens(name: str, max_tokens: int) -> bool:
    filepath = os.path.join(BENCHMARKS_DIR, name, "eval_instruct.py")
    if not os.path.exists(filepath):
        print(f"[WARN] {filepath} not found, skipping {name} max_tokens")
        return False
    with open(filepath, "r") as f:
        content = f.read()
    new_content, c = re.subn(
        r"max_tokens\s*:\s*int\s*=\s*\d+",
        f"max_tokens: int = {max_tokens}",
        content,
    )
    if c == 0:
        print(f"[WARN] {name}: no `max_tokens: int = N` literal found")
        return False
    with open(filepath, "w") as f:
        f.write(new_content)
    print(f"[OK] {name}: max_tokens = {max_tokens}")
    return True


# Upstream evalchemy code benchmarks (LCB / CodeForces / CodeElo) run stdin
# solutions via `exec(code, {})` and only inject `__name__ = "__main__"` when
# the literal `__name__ == "__main__"` appears. `'__main__'` (single quotes),
# `__name__=="__main__"` etc. then resolve `__name__` to 'builtins', the main
# block never runs, and a correct solution is scored as wrong. They also take
# the LAST fenced block even when it is an empty trailing ``` ``` block.
_CODE_UTILS = [
    "LiveCodeBench/livecodebench_utils.py",
    "LiveCodeBenchv5/livecodebench_utils.py",
    "LiveCodeBenchv5_official/livecodebench_utils.py",
    "CodeForces/codeforces_utils.py",
    "CodeElo/codeelo_utils.py",
]
_CODE_EVALS = [
    "LiveCodeBench/eval_instruct.py",
    "LiveCodeBenchv5/eval_instruct.py",
    "LiveCodeBenchv5_official/eval_instruct.py",
    "CodeForces/eval_instruct.py",
    "CodeElo/eval_instruct.py",
]
_MAIN_OLD = """exec(f'__name__ = "__main__"\\n{completion}' if '__name__ == "__main__"' in completion else completion, {})"""
_MAIN_NEW = """exec(f'__name__ = "__main__"\\n{completion}', {})  # extended_eval_setting: main_guard_fix"""
_LAST_OLD = "last_code = code_filter_result[-1]"
_LAST_NEW = ("last_code = next((c for c in reversed(code_filter_result) if c.strip()), code_filter_result[-1])"
             "  # extended_eval_setting: last_nonempty_block")


def _replace_in(rel: str, old: str, new: str, label: str) -> bool:
    filepath = os.path.join(BENCHMARKS_DIR, rel)
    if not os.path.exists(filepath):
        print(f"[WARN] {filepath} not found, skipping {label}")
        return False
    with open(filepath, "r") as f:
        content = f.read()
    if new in content:
        print(f"[OK] {rel}: {label} already applied")
        return True
    if old not in content:
        print(f"[WARN] {rel}: anchor for {label} not found")
        return False
    with open(filepath, "w") as f:
        f.write(content.replace(old, new))
    print(f"[OK] {rel}: {label} applied")
    return True


def patch_code_bench_format() -> bool:
    ok = True
    for rel in _CODE_UTILS:
        ok &= _replace_in(rel, _MAIN_OLD, _MAIN_NEW, "main-guard fix")
    for rel in _CODE_EVALS:
        ok &= _replace_in(rel, _LAST_OLD, _LAST_NEW, "last non-empty code block")
    return ok


if __name__ == "__main__":
    print("=== Extended eval setting: patching n_repeat (evalchemy) ===")
    # Patch the shared RG base first so subclass patches don't get clobbered later.
    patch_rg_common(3)
    for name, n in N_REPEAT.items():
        patch_benchmark(name, n)
    print("=== Extended eval setting: patching repeats (lm_eval) ===")
    for group, n in LM_EVAL_REPEATS.items():
        patch_lm_eval_repeats(group, n)
    print("=== Extended eval setting: patching max_tokens ===")
    for name, mt in MAX_TOKENS.items():
        patch_max_tokens(name, mt)
    print("=== Extended eval setting: applying compatibility fixes ===")
    patch_hmmt_none_safe()
    patch_int_max_str_digits()
    patch_minerva_extractor()
    patch_lm_eval_vllm_token_prompt()
    patch_bbh()
    patch_code_bench_format()
    print("=== Done ===")
