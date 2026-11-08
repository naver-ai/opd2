# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""ExOPD Trainer: OPD with an extra teacher_base model in the reward signal.

Per-token reward at sampled gt:
    per_token_signal = lambda * (eval_gt - teacher_base_gt) - (base_gt - teacher_base_gt)

  - eval_gt         = teacher's log P(gt | prompt + completion[<t])
  - base_gt         = student's log P(gt | prompt + completion[<t])
  - teacher_base_gt = teacher_base's log P(gt | prompt + completion[<t])

Everything else (loss, GRPO PPO clip, KL anchor wiring, no_think handling, etc.)
is inherited from OPDTrainer unchanged.
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F
from accelerate.state import AcceleratorState

from ..configs import ExOPDConfig
from .opd_trainer import OPDTrainer


logger = logging.getLogger(__name__)


class ExOPDTrainer(OPDTrainer):
    """OPDTrainer + frozen teacher_base; reward uses three-model log-prob mix."""

    def __init__(
        self,
        model,
        args: Optional[ExOPDConfig] = None,
        processing_class=None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            args=args,
            processing_class=processing_class,
            **kwargs,
        )
        self.exopd_teacher_base_model: Optional[torch.nn.Module] = None
        if args.exopd_teacher_base:
            self._load_teacher_base_model(args.exopd_teacher_base)
        if self.exopd_teacher_base_model is None:
            raise ValueError(
                "ExOPDTrainer requires --exopd_teacher_base to be set."
            )

    def _load_teacher_base_model(self, model_id_or_path: str) -> None:
        """Load frozen teacher_base. Mirrors OPDTrainer._load_teacher_model but
        stores into self.exopd_teacher_base_model."""
        from transformers import AutoConfig, AutoModelForCausalLM
        from trl.models import prepare_deepspeed

        from open_r1.utils.model_utils import load_causal_lm

        main_unwrapped = self.accelerator.unwrap_model(self.model)
        main_dtype = next(main_unwrapped.parameters()).dtype

        is_fp8 = False
        try:
            cfg = AutoConfig.from_pretrained(model_id_or_path)
            qcfg = getattr(cfg, "quantization_config", None)
            if isinstance(qcfg, dict):
                qm = (qcfg.get("quant_method") or "").lower()
                if "fp8" in qm or qcfg.get("activation_scheme") is not None:
                    is_fp8 = True
            elif qcfg is not None and "fp8" in str(qcfg).lower():
                is_fp8 = True
        except Exception:
            pass

        if self.accelerator.is_main_process:
            print(
                f"  [exopd_teacher_base] loading: {model_id_or_path} "
                f"(fp8={is_fp8}, main_dtype={main_dtype})",
                flush=True,
            )

        # load_causal_lm auto-handles multimodal checkpoints (e.g. Gemma3-27B-Base).
        tb = load_causal_lm(model_id_or_path, torch_dtype="auto" if is_fp8 else main_dtype)
        tb.eval()
        for p in tb.parameters():
            p.requires_grad_(False)

        deepspeed_plugin = AcceleratorState().deepspeed_plugin
        force_z3 = bool(self.opd_args.opd_teacher_zero3)
        wrap_kind = "replicated"
        if is_fp8:
            if force_z3 and self.accelerator.is_main_process:
                print(
                    "  [exopd_teacher_base] WARNING: opd_teacher_zero3=True ignored "
                    "for FP8 model (stage-3 incompatible with block-FP8 weights)",
                    flush=True,
                )
            tb = tb.to(self.accelerator.device)
            tb = self.accelerator.prepare_model(tb, evaluation_mode=True)
        elif deepspeed_plugin is not None:
            if force_z3:
                tb = self._prepare_teacher_stage3(tb, deepspeed_plugin)
                wrap_kind = "ZeRO-3 (forced)"
            else:
                tb = prepare_deepspeed(tb, self.accelerator)
                wrap_kind = "ZeRO via main plugin"
        else:
            tb = self.accelerator.prepare_model(tb, evaluation_mode=True)

        self.exopd_teacher_base_model = tb

        if self.accelerator.is_main_process:
            n_params = sum(p.numel() for p in tb.parameters())
            print(
                f"  [exopd_teacher_base] loaded: {n_params/1e9:.2f}B params"
                f"{' (FP8 native)' if is_fp8 else ''} [{wrap_kind}]",
                flush=True,
            )

    def _compute_opd_rewards(
        self,
        prompts_text: list[str],
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        solutions: list[str],
        teacher_prompts_text: Optional[list[str]] = None,
    ) -> dict:
        """Three-model per-token signal at sampled gt:
            per_token_signal = λ·(eval_gt - tb_gt) - (base_gt - tb_gt)

        teacher_prompts_text (opd_teacher_template): teacher-template-rendered
        prompts; used for BOTH teacher and teacher_base forwards (they share the
        teacher prompt convention). Takes precedence over no_think_teacher strip.
        """
        args = self.opd_args  # ExOPDConfig
        device = self.accelerator.device
        tokenizer = self.processing_class
        B = len(prompts_text)
        T_max = completion_ids.size(1)

        per_token_signal_list: list[Optional[torch.Tensor]] = []
        is_invalid_list: list[bool] = []

        base_model = self.model
        eval_model = (
            self.opd_teacher_model
            if self.opd_teacher_model is not None else self.model
        )
        tb_model = self.exopd_teacher_base_model

        with torch.no_grad():
            for idx in range(B):
                prompt_text = prompts_text[idx]
                comp_ids_row = completion_ids[idx]
                comp_mask_row = completion_mask[idx]

                is_invalid = False
                valid_len = comp_mask_row.sum().item()
                if valid_len <= 1:
                    is_invalid = True
                    valid_len = max(valid_len, 1)
                comp_tokens = comp_ids_row[:valid_len]
                if len(comp_tokens) == 0:
                    is_invalid = True
                    comp_tokens = comp_ids_row[:1]
                comp_tensor = comp_tokens.unsqueeze(0)

                prompt_encoded = tokenizer(
                    prompt_text, return_tensors="pt", add_special_tokens=False
                )
                prompt_ids = prompt_encoded["input_ids"].to(device)

                # Teacher and teacher_base share the same prompt convention
                # (both are no-think models when opd_no_think_teacher=True).
                # Build teacher_prompt_ids BEFORE forwards so the helper can stream
                # through base/eval/tb without holding big fp32 [1, T, V] tensors.
                if teacher_prompts_text is not None:
                    # opd_teacher_template: teacher's own chat_template rendering.
                    teacher_prompt_encoded = tokenizer(
                        teacher_prompts_text[idx], return_tensors="pt", add_special_tokens=False
                    )
                    teacher_prompt_ids = teacher_prompt_encoded["input_ids"].to(device)
                elif args.opd_no_think_mode and args.opd_no_think_teacher:
                    teacher_prompt_text = self._strip_nothink_block(prompt_text)
                    teacher_prompt_encoded = tokenizer(
                        teacher_prompt_text, return_tensors="pt", add_special_tokens=False
                    )
                    teacher_prompt_ids = teacher_prompt_encoded["input_ids"].to(device)
                else:
                    teacher_prompt_ids = prompt_ids

                reward_temp = self.temperature
                # V_min from configs (Qwen3 family: consistent across base/eval/tb).
                V_min = min(
                    self.accelerator.unwrap_model(base_model).config.vocab_size,
                    self.accelerator.unwrap_model(eval_model).config.vocab_size,
                    self.accelerator.unwrap_model(tb_model).config.vocab_size,
                )
                gt_ids = comp_tensor.clamp(max=V_min - 1).unsqueeze(-1)

                # Three memory-efficient forwards: each releases its full-V tensors
                # before returning, so only base_gt / eval_gt / tb_gt survive.
                base_gt = self._forward_and_get_gt_lp(
                    base_model, prompt_ids, comp_tensor,
                    reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids,
                )
                eval_gt = self._forward_and_get_gt_lp(
                    eval_model, teacher_prompt_ids, comp_tensor,
                    reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids,
                )
                tb_gt = self._forward_and_get_gt_lp(
                    tb_model, teacher_prompt_ids, comp_tensor,
                    reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids,
                )

                lam = args.exopd_lambda
                per_token_signal = lam * (eval_gt - tb_gt) - (base_gt - tb_gt)
                # NOTE: the former λ-normalization (`if lam > 1.5: per_token_signal /= lam`)
                # has been removed. It was a custom addition that is not part of the ExOPD
                # formulation in the paper, so the signal is now used as-is for every λ
                # (λ <= 1.5 was never normalized and is unchanged).
                # Constant bias (same absolute offset as OPD).
                per_token_signal = per_token_signal - args.opd_rewards_bias

                per_token_signal = torch.nan_to_num(
                    per_token_signal, nan=0.0, posinf=0.0, neginf=0.0
                ).detach().squeeze(0)

                if is_invalid:
                    per_token_signal_list.append(None)
                else:
                    per_token_signal_list.append(per_token_signal)
                is_invalid_list.append(is_invalid)

        signals_padded = torch.zeros(B, T_max, dtype=torch.float32, device=device)
        signals_mask = torch.zeros(B, T_max, dtype=torch.bool, device=device)
        for i, sig in enumerate(per_token_signal_list):
            if sig is None:
                continue
            L = min(sig.shape[0], T_max)
            signals_padded[i, :L] = sig[:L].to(torch.float32)
            signals_mask[i, :L] = True
        invalid = torch.tensor(is_invalid_list, dtype=torch.bool, device=device)

        self._log_reward_summary(signals_padded, signals_mask, invalid, completion_mask)

        return {
            "signals": signals_padded,
            "mask": signals_mask,
            "invalid": invalid,
        }
