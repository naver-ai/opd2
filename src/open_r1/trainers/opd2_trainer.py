# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""OPD2 Trainer: OPD with the OPDPO v68 signal (rewards_type=18 + pre_centering)
hardwired — no ablation switches, no rewards_type selection.

Per-token reward at sampled gt (pre_centering ALWAYS on, mean_ratio ≡ 1):
    signal = (eval_gt - tb_gt) - (E_base[eval_logp] - E_base[tb_logp])
    d_base = (eval_gt - base_gt) - (E_base[eval_logp] - E_base[base_logp])
    per_token_signal = 0 where signal · d_base < 0, else signal
    per_token_signal -= opd_rewards_bias

  - eval_gt / base_gt / tb_gt = teacher / student / teacher_base log P(gt | ctx)
  - E_base[X] = Σ_v base_prob_v · X_v  (student's distribution as the expectation
    weight; top-K-truncated when opd2_rewards_top_k > 0 — base_prob outside the
    student's top-K is ≈0 so the truncation is near-lossless, same as OPDPO)

Equivalent OPDPO setting (q17b_v68_*_pc yaml lineage):
    --opdpo_rewards_type 18  --opdpo_rewards_type_13_pre_centering true
    (opdpo_rewards_18_ablation unset, opdpo_mean_ratio 1.0, opdpo_mean_bias 0.0)

Everything else (loss, GRPO PPO clip, no_think/only_think handling, teacher
template, gen_loss_weight, save patching, etc.) is inherited from OPDTrainer
unchanged — parallel to ExOPDTrainer:
  - reward forward temperature is `self.temperature`
  - disable_adv_norm always (advantages = rewards)
  - dense per-token rewards by design
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F
from accelerate.state import AcceleratorState

from ..configs import OPD2Config
from .opd_trainer import OPDTrainer


logger = logging.getLogger(__name__)


class OPD2Trainer(OPDTrainer):
    """OPDTrainer + frozen teacher_base; v68 type-18+pc per-token signal."""

    def __init__(
        self,
        model,
        args: Optional[OPD2Config] = None,
        processing_class=None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            args=args,
            processing_class=processing_class,
            **kwargs,
        )
        # The type-18 signal is meaningless without a real teacher
        # (eval would fall back to self.model).
        if self.opd_teacher_model is None:
            raise ValueError("OPD2Trainer requires --opd_teacher to be set.")
        self.opd2_teacher_base_model: Optional[torch.nn.Module] = None
        if args.opd2_teacher_base:
            self._load_teacher_base_model(args.opd2_teacher_base)
        if self.opd2_teacher_base_model is None:
            raise ValueError(
                "OPD2Trainer requires --opd2_teacher_base to be set."
            )

    def _load_teacher_base_model(self, model_id_or_path: str) -> None:
        """Load frozen teacher_base. Mirrors OPDTrainer._load_teacher_model but
        stores into self.opd2_teacher_base_model."""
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
                f"  [opd2_teacher_base] loading: {model_id_or_path} "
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
                    "  [opd2_teacher_base] WARNING: opd_teacher_zero3=True ignored "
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

        self.opd2_teacher_base_model = tb

        if self.accelerator.is_main_process:
            n_params = sum(p.numel() for p in tb.parameters())
            print(
                f"  [opd2_teacher_base] loaded: {n_params/1e9:.2f}B params"
                f"{' (FP8 native)' if is_fp8 else ''} [{wrap_kind}]",
                flush=True,
            )

    def _forward_and_get_logp_topk(
        self,
        model: torch.nn.Module,
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        *,
        reward_temp: float,
        V_min: int,
        gt_ids: torch.Tensor,
        K: Optional[int] = None,
        topk_idx: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Memory-efficient forward + full-V log_softmax → keep only top-K cols.

        Adapted from OPDPOTrainer._forward_and_get_logp_topk. OPD2's mean
        corrections E_base[·] need per-vocab log-probs (unlike OPD/ExOPD which
        only need gt), so OPDTrainer._forward_and_get_gt_lp is not enough.
        log_softmax is over the FULL vocab (log-probs stay comparable across
        base/eval/tb); the big [1, T, V] tensor is released before returning.

        Modes:
          - K given, topk_idx=None  → base mode: compute topk on this model's
            log_prob, with gt forcing (overwrite last topK entry if gt missing).
          - topk_idx given          → eval/tb mode: gather at the given indices.

        Returns (FULL-VOCAB-normalized):
          gt_lp:         [1, T]      log P(gt) at sampled token
          log_prob_topk: [1, T, K]   log P at top-K positions
          topk_idx:      [1, T, K]   int64 indices used (echoed back)
        """
        full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        comp_len = completion_ids.shape[1]
        with torch.autocast(device_type="cuda", enabled=True):
            outputs = model(input_ids=full_ids, use_cache=False)
        # Slice + V_min clamp + sanitize in native dtype (typically bf16).
        logits = outputs.logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :]
        if logits.size(-1) != V_min:
            logits = logits[..., :V_min]
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)

        # Full-V log_softmax in input dtype (bf16) to keep the [1, T, V] peak
        # small; PyTorch accumulates in fp32 internally.
        log_prob_full = F.log_softmax(logits / reward_temp, dim=-1)
        del logits

        gt_lp = log_prob_full.gather(-1, gt_ids).squeeze(-1)

        # topk_idx: computed here for base; provided by caller for eval/tb.
        if topk_idx is None:
            assert K is not None, "Provide either topk_idx (eval/tb) or K (base)."
            topk_idx = log_prob_full.topk(K, dim=-1).indices  # [1, T, K] int64
            # Force-include gt: guard the rare top-K miss by overwriting the
            # smallest entry.
            gt_in_topk = (topk_idx == gt_ids).any(dim=-1, keepdim=True)
            last_col = torch.zeros_like(topk_idx, dtype=torch.bool)
            last_col[..., -1] = True
            override = last_col & ~gt_in_topk
            topk_idx = torch.where(override, gt_ids.expand_as(topk_idx), topk_idx)

        log_prob_topk = log_prob_full.gather(-1, topk_idx)
        del log_prob_full  # release [1, T, V] before return

        return gt_lp, log_prob_topk, topk_idx

    def _compute_opd_rewards(
        self,
        prompts_text: list[str],
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        solutions: list[str],
        teacher_prompts_text: Optional[list[str]] = None,
    ) -> dict:
        """v68 (type-18 + pre_centering) per-token signal at sampled gt:
            signal = (eval_gt − tb_gt) − (E_base[eval] − E_base[tb])
            d_base = (eval_gt − base_gt) − (E_base[eval] − E_base[base])
            signal = 0 where signal·d_base < 0

        teacher_prompts_text (opd_teacher_template): teacher-template-rendered
        prompts; used for BOTH teacher and teacher_base forwards (they share the
        teacher prompt convention). Takes precedence over no_think_teacher strip.
        """
        args = self.opd_args  # OPD2Config
        device = self.accelerator.device
        tokenizer = self.processing_class
        B = len(prompts_text)
        T_max = completion_ids.size(1)

        per_token_signal_list: list[Optional[torch.Tensor]] = []
        is_invalid_list: list[bool] = []

        base_model = self.model
        eval_model = self.opd_teacher_model
        tb_model = self.opd2_teacher_base_model

        with torch.no_grad():
            for idx in range(B):
                prompt_text = prompts_text[idx]
                comp_ids_row = completion_ids[idx]
                comp_mask_row = completion_mask[idx]

                # Every rank must run identical number of forwards (ZeRO-3
                # all-gathers). Invalid rows fall back to a length-1 forward and
                # get NaN'd downstream.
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

                # top_k ≤ 0 → K = V_min degenerates to the exact full-vocab case
                # through the same code path.
                top_k = args.opd2_rewards_top_k
                K = min(top_k, V_min) if top_k > 0 else V_min

                # Three memory-efficient forwards: each releases its full-V
                # tensors before returning; only [1, T, K] columns survive.
                base_gt, base_log_prob, topk_idx = self._forward_and_get_logp_topk(
                    base_model, prompt_ids, comp_tensor,
                    reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids, K=K,
                )
                eval_gt, eval_log_prob, _ = self._forward_and_get_logp_topk(
                    eval_model, teacher_prompt_ids, comp_tensor,
                    reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids, topk_idx=topk_idx,
                )
                tb_gt, tb_log_prob, _ = self._forward_and_get_logp_topk(
                    tb_model, teacher_prompt_ids, comp_tensor,
                    reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids, topk_idx=topk_idx,
                )

                # E_base[·] with the student's TRUE softmax prob as weight.
                # NOTE: kept in the log-probs' native (bf16) dtype to match the
                # original opdpo reward path exactly (opdpo does NOT upcast here).
                # Reverted from fp32 on 2026-07-24 for byte-level reproduce parity.
                base_prob = base_log_prob.exp()
                mean_eval_logp = (base_prob * eval_log_prob).sum(dim=-1)
                mean_tb_logp = (base_prob * tb_log_prob).sum(dim=-1)
                mean_base_logp = (base_prob * base_log_prob).sum(dim=-1)

                # type-18 signal, pre_centering always on (mean_ratio ≡ 1):
                per_token_signal = (eval_gt - tb_gt) - (mean_eval_logp - mean_tb_logp)
                d_base = (eval_gt - base_gt) - (mean_eval_logp - mean_base_logp)
                per_token_signal = torch.where(
                    (per_token_signal * d_base) < 0,
                    torch.zeros_like(per_token_signal), per_token_signal,
                )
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
