from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Dataset

from .defaults import (
    ADAM_BETA1,
    ADAM_BETA2,
    BETA_OUT,
    BETA_STEP,
    GRADIENT_ACCUMULATION_STEPS,
    KTO_LEARNING_RATE,
    LAMBDA_D,
    LAMBDA_D_STEP,
    LAMBDA_STEP,
    LAMBDA_U,
    LAMBDA_U_STEP,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_LENGTH,
    MIN_LR_RATIO,
    NUM_TRAIN_EPOCHS,
    PER_DEVICE_BATCH_SIZE,
    WARMUP_STEPS,
)
from .chat import DEFAULT_SYSTEM_PROMPT, build_full_and_prompt_ids


def top_level_def_end_char_positions(code: str) -> List[int]:
    """Return end-char positions (0-based) of top-level defs/classes, in order."""
    if not code or not code.strip():
        return []

    try:
        tree = ast.parse(code)
    except Exception:
        return []

    lines = code.splitlines(True)
    line_starts: List[int] = []
    acc = 0
    for ln in lines:
        line_starts.append(acc)
        acc += len(ln)

    out: List[int] = []
    for node in getattr(tree, "body", []) or []:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end_lineno = getattr(node, "end_lineno", None)
            end_col = getattr(node, "end_col_offset", None)
            if not end_lineno:
                end_lineno = getattr(node, "lineno", None)
            if not end_lineno:
                continue
            end_lineno = int(end_lineno)
            if end_lineno < 1 or end_lineno > len(lines):
                continue
            if end_col is None:
                end_col = len(lines[end_lineno - 1])
            end_col = int(end_col)
            end_char = line_starts[end_lineno - 1] + max(0, end_col)
            out.append(min(max(end_char, 0), len(code)))

    return out


def step_end_token_counts(
    answer: str,
    tokenizer,
    num_steps: int,
) -> Optional[List[int]]:
    """Compute step end boundaries as token-counts within answer content.

    Returns None if we cannot confidently align boundaries to `num_steps`.
    """
    ends = top_level_def_end_char_positions(answer)
    if len(ends) != int(num_steps):
        return None

    try:
        enc = tokenizer(
            answer,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = enc.get("offset_mapping")
        if offsets is None:
            return None
        token_end_offsets = [int(e) for (_, e) in offsets]
        if not token_end_offsets:
            return None

        import bisect

        counts: List[int] = []
        for cend in ends:
            # number of tokens whose end <= cend
            k = bisect.bisect_right(token_end_offsets, int(cend))
            # Ensure at least 1 token, and monotonic.
            k = max(1, min(k, len(token_end_offsets)))
            if counts and k < counts[-1]:
                k = counts[-1]
            counts.append(k)

        return counts
    except Exception:
        return None


def preprocess_record(
    rec: Dict[str, Any],
    tokenizer,
    system_prompt: str,
    max_length: int,
) -> Optional[Dict[str, Any]]:
    prompt = str(rec.get("prompt") or "")
    answer = str(rec.get("answer") or "")

    outcome = 1 if int(rec.get("outcome_label") or 0) == 1 else 0
    step_masks_raw = rec.get("step_masks") or []
    step_labels_raw = rec.get("step_labels") or []

    if not isinstance(step_masks_raw, list):
        step_masks_raw = []
    if not isinstance(step_labels_raw, list):
        step_labels_raw = []

    num_steps = max(len(step_masks_raw), len(step_labels_raw))
    if len(step_masks_raw) < num_steps:
        step_masks_raw = list(step_masks_raw) + [0] * (num_steps - len(step_masks_raw))
    if len(step_labels_raw) < num_steps:
        step_labels_raw = list(step_labels_raw) + [None] * (num_steps - len(step_labels_raw))

    step_masks = [1 if int(m) == 1 else 0 for m in step_masks_raw[:num_steps]]
    step_labels = [(-1 if (y is None or int(y) == -1) else (1 if int(y) == 1 else 0)) for y in step_labels_raw[:num_steps]]

    ans_enc = tokenizer(answer, add_special_tokens=False)
    answer_len = int(len(ans_enc.get("input_ids") or []))
    if answer_len <= 0:
        return None

    full_ids, prompt_ids = build_full_and_prompt_ids(tokenizer, prompt, answer, system_prompt)
    answer_start = len(prompt_ids)

    if len(full_ids) > max_length:
        overflow = len(full_ids) - max_length
        if overflow >= answer_start:
            return None
        full_ids = full_ids[overflow:]
        answer_start -= overflow

    attention_mask = [1] * len(full_ids)

    ends = step_end_token_counts(answer, tokenizer, num_steps)
    if ends is None:
        step_masks = [0] * num_steps
        step_labels = [-1] * num_steps
        ends = [answer_len] * num_steps

    ends = [max(1, min(int(e), answer_len)) for e in ends]

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "answer_start": int(answer_start),
        "answer_len": int(answer_len),
        "outcome_label": int(outcome),
        "num_steps": int(num_steps),
        "step_end": ends,
        "step_masks": step_masks,
        "step_labels": step_labels,
    }

@dataclass
class DataCollatorForStepKTO:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        input_ids = []
        attention_mask = []
        answer_start = []
        answer_len = []
        outcome_label = []
        num_steps = []

        max_steps = max(int(f.get("num_steps", 0)) for f in features)
        step_end = []
        step_masks = []
        step_labels = []

        for f in features:
            ids = list(f["input_ids"])
            am = list(f["attention_mask"])
            pad = max_len - len(ids)
            if pad > 0:
                ids = ids + [pad_id] * pad
                am = am + [0] * pad

            input_ids.append(ids)
            attention_mask.append(am)
            answer_start.append(int(f["answer_start"]))
            answer_len.append(int(f["answer_len"]))
            outcome_label.append(int(f["outcome_label"]))
            num_steps.append(int(f["num_steps"]))

            se = list(f.get("step_end", []))
            sm = list(f.get("step_masks", []))
            sl = list(f.get("step_labels", []))

            se = se[:max_steps] + [-1] * max(0, max_steps - len(se))
            sm = sm[:max_steps] + [0] * max(0, max_steps - len(sm))
            sl = sl[:max_steps] + [-1] * max(0, max_steps - len(sl))

            step_end.append(se)
            step_masks.append(sm)
            step_labels.append(sl)

        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "answer_start": torch.tensor(answer_start, dtype=torch.long),
            "answer_len": torch.tensor(answer_len, dtype=torch.long),
            "outcome_label": torch.tensor(outcome_label, dtype=torch.long),
            "num_steps": torch.tensor(num_steps, dtype=torch.long),
            "step_end": torch.tensor(step_end, dtype=torch.long),
            "step_masks": torch.tensor(step_masks, dtype=torch.long),
            "step_labels": torch.tensor(step_labels, dtype=torch.long),
        }
        return batch

class StepKTOTrainer(torch.nn.Module):
    """Compute outcome-level KTO plus masked function-level KTO."""

    def __init__(
        self,
        model,
        beta_out: float,
        beta_step: float,
        lambda_D_outcome: float,
        lambda_U_outcome: float,
        lambda_D_step: float,
        lambda_U_step: float,
        lambda_step: float,
        kl_chunk_size: int = 32,
    ):
        super().__init__()
        self.model = model
        self.beta = float(beta_out)
        self.beta_step = float(beta_step)
        self.lambda_D_outcome = float(lambda_D_outcome)
        self.lambda_U_outcome = float(lambda_U_outcome)
        self.lambda_D_step = float(lambda_D_step)
        self.lambda_U_step = float(lambda_U_step)
        self.lambda_step = float(lambda_step)
        self.kl_chunk_size = int(kl_chunk_size)

    def _token_logps_from_logits(self, logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return per-token log-probabilities for targets (shape B x (L-1))."""
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous().to(shift_logits.dtype)

        vocab = shift_logits.size(-1)
        loss_flat = F.cross_entropy(
            shift_logits.view(-1, vocab),
            shift_labels.view(-1),
            reduction="none",
        )
        logp = (-loss_flat).view(shift_labels.size(0), shift_labels.size(1))
        logp = logp * shift_mask
        return logp

    def _token_kls_from_cpu(self, pol_logits_cpu: torch.Tensor, ref_logits_gpu: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Compute per-token KL by streaming policy logits chunks from CPU to save VRAM."""
        shift_mask = attention_mask[:, 1:].contiguous().to(ref_logits_gpu.dtype)

        _, T = shift_mask.shape
        chunk = max(1, int(self.kl_chunk_size))
        kl_parts: List[torch.Tensor] = []

        with torch.no_grad():
            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                pol_chunk = pol_logits_cpu[:, s:e, :].to(ref_logits_gpu.device).float()
                ref_chunk = ref_logits_gpu[:, s:e, :].float()
                logp_pol = F.log_softmax(pol_chunk, dim=-1)
                logp_ref = F.log_softmax(ref_chunk, dim=-1)
                p_pol = logp_pol.exp()
                kl_chunk = (p_pol * (logp_pol - logp_ref)).sum(dim=-1)
                kl_parts.append(kl_chunk.to(shift_mask.dtype))
                del pol_chunk, ref_chunk, logp_pol, logp_ref, p_pol, kl_chunk

        kl_tok = torch.cat(kl_parts, dim=1) * shift_mask
        return kl_tok.detach()

    def _distributed_mean_or_fallback(
        self,
        values: List[torch.Tensor],
        fallback: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        local_sum = torch.zeros((), device=device, dtype=torch.float32)
        for v in values:
            local_sum = local_sum + v.detach().to(device=device, dtype=torch.float32)

        local_count = torch.tensor(len(values), device=device, dtype=torch.int64)

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_count, op=dist.ReduceOp.SUM)

        if int(local_count.item()) > 0:
            return (local_sum / local_count.to(dtype=torch.float32)).to(device=device, dtype=dtype)
        return fallback


    def forward(self, batch: Dict[str, torch.Tensor], model=None) -> torch.Tensor:
        model = model if model is not None else self.model

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        answer_start = batch["answer_start"]
        answer_len = batch["answer_len"]
        outcome_label = batch["outcome_label"]

        num_steps = batch["num_steps"]
        step_end = batch["step_end"]
        step_masks = batch["step_masks"]
        step_labels = batch["step_labels"]

        device = input_ids.device
        B = input_ids.size(0)
        adapter_owner = model.module if hasattr(model, "module") else model

        pol_out = model(input_ids=input_ids, attention_mask=attention_mask)
        pol_logits = pol_out.logits
        pol_dtype = pol_logits.dtype
        pol_logp = self._token_logps_from_logits(pol_logits, input_ids, attention_mask)

        # Keep only one full-vocabulary logit tensor on the GPU at a time.
        pol_logits_cpu = pol_logits[:, :-1, :].detach().to("cpu")

        del pol_out, pol_logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with torch.no_grad():
            if hasattr(adapter_owner, "disable_adapter"):
                with adapter_owner.disable_adapter():
                    ref_out = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                ref_out = model(input_ids=input_ids, attention_mask=attention_mask)

        ref_logits = ref_out.logits
        ref_logp = self._token_logps_from_logits(ref_logits, input_ids, attention_mask)
        kl_tok = self._token_kls_from_cpu(pol_logits_cpu, ref_logits, attention_mask)
        del pol_logits_cpu, ref_logits, ref_out

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        losses: List[torch.Tensor] = []
        deferred: List[Dict[str, Any]] = []
        outcome_kls: List[torch.Tensor] = []
        step_kls: List[torch.Tensor] = []

        zero = torch.zeros((), device=device, dtype=pol_dtype)

        for b in range(B):
            a0 = int(answer_start[b].item())
            alen = int(answer_len[b].item())

            start_t = max(0, a0 - 1)
            end_t = min(pol_logp.size(1), start_t + alen)

            if end_t <= start_t:
                continue

            r_tok = (pol_logp[b, start_t:end_t] - ref_logp[b, start_t:end_t])
            k_tok = kl_tok[b, start_t:end_t]
            r_out = r_tok.sum()

            outcome_kls.append(k_tok.sum())

            S = int(num_steps[b].item())
            if S <= 0:
                deferred.append({
                    "r_out": r_out,
                    "y_out": int(outcome_label[b].item()),
                    "S": 0,
                    "m_count": 0,
                    "step_items": [],
                })
                continue

            ends = step_end[b, :S]
            masks = step_masks[b, :S]
            labels = step_labels[b, :S]

            csum_r = torch.cumsum(r_tok, dim=0)
            for i in range(S):
                end_i = int(ends[i].item())
                if end_i <= 0:
                    continue
                end_i = min(end_i, k_tok.size(0))
                start_i = 0 if i == 0 else int(ends[i - 1].item())
                start_i = max(0, min(start_i, k_tok.size(0)))
                if end_i > start_i:
                    step_kls.append(k_tok[start_i:end_i].sum())

            valid_steps: List[int] = []
            for i in range(S):
                if int(masks[i].item()) != 1:
                    continue
                yi = int(labels[i].item())
                if yi not in (0, 1):
                    continue
                valid_steps.append(i)

            step_items: List[Tuple[int, torch.Tensor]] = []
            m_count = 0

            for i in valid_steps:
                yi = int(labels[i].item())
                end_i = int(ends[i].item())
                if end_i <= 0:
                    continue
                end_i = min(end_i, csum_r.size(0))

                start_i = 0 if i == 0 else int(ends[i - 1].item())
                start_i = max(0, min(start_i, csum_r.size(0)))
                if end_i <= start_i:
                    continue
                r_i = r_tok[start_i:end_i].sum()

                step_items.append((yi, r_i))
                m_count += 1

            deferred.append({
                "r_out": r_out,
                "y_out": int(outcome_label[b].item()),
                "S": S,
                "m_count": m_count,
                "step_items": step_items,
            })

        outcome_kl_reference = self._distributed_mean_or_fallback(
            outcome_kls, zero, device=device, dtype=pol_dtype
        )
        step_kl_reference = self._distributed_mean_or_fallback(
            step_kls, zero, device=device, dtype=pol_dtype
        )

        for item in deferred:
            r_out = item["r_out"]
            y_out = item["y_out"]

            if y_out == 1:
                v_out = self.lambda_D_outcome * torch.sigmoid(
                    self.beta * (r_out - outcome_kl_reference)
                )
                l_out = self.lambda_D_outcome - v_out
            else:
                v_out = self.lambda_U_outcome * torch.sigmoid(
                    self.beta * (outcome_kl_reference - r_out)
                )
                l_out = self.lambda_U_outcome - v_out

            S = item["S"]
            if S <= 0:
                losses.append(l_out)
                continue

            m_count = item["m_count"]
            step_items = item["step_items"]

            if m_count > 0:
                step_terms: List[torch.Tensor] = []
                for yi, r_i in step_items:
                    if yi == 1:
                        v_i = self.lambda_D_step * torch.sigmoid(
                            self.beta_step * (r_i - step_kl_reference)
                        )
                        term = self.lambda_D_step - v_i
                    else:
                        v_i = self.lambda_U_step * torch.sigmoid(
                            self.beta_step * (step_kl_reference - r_i)
                        )
                        term = self.lambda_U_step - v_i
                    step_terms.append(term)

                step_loss = torch.stack(step_terms).mean()
                coverage = float(m_count) / float(S)
                step_loss = step_loss * coverage
            else:
                step_loss = torch.zeros((), device=device, dtype=pol_dtype)

            weighted_step_loss = self.lambda_step * step_loss
            losses.append(l_out + weighted_step_loss)

        if not losses:
            return torch.zeros((), device=device, dtype=pol_dtype, requires_grad=True)

        return torch.stack(losses).mean()



def count_kto_label_stats(ds) -> Dict[str, int]:
    """Count outcome and supervised step labels on the mapped training dataset."""
    outcome_pos = 0
    outcome_neg = 0
    step_pos = 0
    step_neg = 0

    for ex in ds:
        if int(ex.get("outcome_label", 0)) == 1:
            outcome_pos += 1
        else:
            outcome_neg += 1

        num_steps = int(ex.get("num_steps", 0))
        masks = list(ex.get("step_masks", []))[:num_steps]
        labels = list(ex.get("step_labels", []))[:num_steps]
        for m, y in zip(masks, labels):
            if int(m) != 1:
                continue
            yi = int(y)
            if yi == 1:
                step_pos += 1
            elif yi == 0:
                step_neg += 1

    return {
        "outcome_pos": outcome_pos,
        "outcome_neg": outcome_neg,
        "step_pos": step_pos,
        "step_neg": step_neg,
    }

def main() -> None:
    ap = argparse.ArgumentParser(description="Train KTO or function-supervised Step-KTO with LoRA.")
    ap.add_argument("--dataset", type=str, required=True, help="Path to final Step-KTO JSONL dataset")
    ap.add_argument("--model", type=str, required=True, help="Hugging Face model name or path")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--method", choices=["stepkto", "kto"], default="stepkto")

    ap.add_argument("--max-length", type=int, default=MAX_LENGTH)

    ap.add_argument("--lora-r", type=int, default=LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    ap.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT)
    ap.add_argument(
        "--lora-target-modules",
        type=str,
        default=LORA_TARGET_MODULES,
        help="Comma-separated module names to apply LoRA to",
    )

    ap.add_argument("--learning-rate", type=float, default=KTO_LEARNING_RATE)
    ap.add_argument("--weight-decay", type=float, default=0)
    ap.add_argument("--adam-beta1", type=float, default=ADAM_BETA1)
    ap.add_argument("--adam-beta2", type=float, default=ADAM_BETA2)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--num-train-epochs", type=float, default=NUM_TRAIN_EPOCHS)
    ap.add_argument("--per-device-train-batch-size", type=int, default=PER_DEVICE_BATCH_SIZE)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    ap.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    ap.add_argument("--min-lr-ratio", type=float, default=MIN_LR_RATIO)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)

    ap.add_argument("--logging-steps", type=int, default=10)

    ap.add_argument("--beta-out", type=float, default=BETA_OUT)
    ap.add_argument("--beta-step", type=float, default=BETA_STEP)
    ap.add_argument("--lambda-d", type=float, default=LAMBDA_D)
    ap.add_argument("--lambda-u", type=float, default=LAMBDA_U)
    ap.add_argument("--lambda-d-step", type=float, default=LAMBDA_D_STEP)
    ap.add_argument("--lambda-u-step", type=float, default=LAMBDA_U_STEP)
    ap.add_argument("--lambda-step", type=float, default=LAMBDA_STEP)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-rank", "--local_rank", type=int, default=-1)

    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    args.local_rank = local_rank
    if local_rank >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": local_rank} if local_rank >= 0 else "auto",
        attn_implementation="sdpa"
    )

    from peft import LoraConfig, get_peft_model

    target_modules = [s.strip() for s in args.lora_target_modules.split(",") if s.strip()]
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    def dataset_generator():
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                yield {
                    "prompt": record.get("prompt", ""),
                    "answer": record.get("answer", ""),
                    "outcome_label": record.get("outcome_label", 0),
                    "step_masks": record.get("step_masks", []),
                    "step_labels": [-1 if x is None else x for x in record.get("step_labels", [])]
                }

    ds = Dataset.from_generator(dataset_generator)

    train_ds = ds

    def _map_fn(ex):
        out = preprocess_record(
            ex,
            tokenizer=tokenizer,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            max_length=int(args.max_length),
        )
        if out is None:
            return {
                "input_ids": [0],
                "attention_mask": [0],
                "answer_start": 0,
                "answer_len": 0,
                "outcome_label": 0,
                "num_steps": 0,
                "step_end": [0],
                "step_masks": [0],
                "step_labels": [0],
                "_drop": True
            }
        out["_drop"] = False
        return out

    train_ds = train_ds.map(_map_fn, remove_columns=train_ds.column_names)
    train_ds = train_ds.filter(lambda x: not x.get("_drop", False))
    train_ds = train_ds.shuffle(seed=args.seed)

    print(f"[data] train size: {len(train_ds)}")

    stats = count_kto_label_stats(train_ds)
    lambda_d_outcome = float(args.lambda_d)
    lambda_u_outcome = float(args.lambda_u)
    lambda_d_step = float(args.lambda_d_step)
    lambda_u_step = float(args.lambda_u_step)

    outcome_ratio = (lambda_d_outcome * max(1, stats["outcome_pos"])) / max(1e-12, (lambda_u_outcome * max(1, stats["outcome_neg"])))
    step_ratio = (lambda_d_step * max(1, stats["step_pos"])) / max(1e-12, (lambda_u_step * max(1, stats["step_neg"])))

    print("[label-stats] outcome_pos / outcome_neg:", stats["outcome_pos"], "/", stats["outcome_neg"])
    print("[label-stats] step_pos / step_neg:", stats["step_pos"], "/", stats["step_neg"])
    print(f"[lambdas] outcome lambda_D={lambda_d_outcome:.6f} lambda_U={lambda_u_outcome:.6f} weighted_ratio={outcome_ratio:.6f}")
    print(f"[lambdas] step    lambda_D={lambda_d_step:.6f} lambda_U={lambda_u_step:.6f} weighted_ratio={step_ratio:.6f}")

    collator = DataCollatorForStepKTO(tokenizer)

    stepkto = StepKTOTrainer(
        model=model,
        beta_out=args.beta_out,
        beta_step=args.beta_step,
        lambda_D_outcome=lambda_d_outcome,
        lambda_U_outcome=lambda_u_outcome,
        lambda_D_step=lambda_d_step,
        lambda_U_step=lambda_u_step,
        lambda_step=0.0 if args.method == "kto" else args.lambda_step,
    )

    class HFTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss = stepkto(inputs, model=model)
            return (loss, None) if return_outputs else loss

        def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
            if optimizer is None:
                optimizer = self.optimizer
            if optimizer is None:
                raise ValueError("Optimizer must be created before scheduler")

            warmup_steps = int(args.warmup_steps)
            min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.0) or 0.0)

            def lr_lambda(step: int) -> float:
                if num_training_steps <= 0:
                    return 1.0
                if warmup_steps > 0 and step < warmup_steps:
                    return float(step) / float(max(1, warmup_steps))

                denom = max(1, num_training_steps - warmup_steps)
                progress = float(step - warmup_steps) / float(denom)
                progress = min(1.0, max(0.0, progress))

                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            return self.lr_scheduler

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        seed=int(args.seed),
        num_train_epochs=float(args.num_train_epochs),
        per_device_train_batch_size=int(args.per_device_train_batch_size),
        gradient_accumulation_steps=int(args.gradient_accumulation_steps),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        warmup_steps=int(args.warmup_steps),
        adam_beta1=float(args.adam_beta1),
        adam_beta2=float(args.adam_beta2),
        adam_epsilon=float(args.adam_eps),
        optim="adamw_torch",
        max_grad_norm=float(args.max_grad_norm),
        fp16=False,
        bf16=True,
        logging_steps=int(args.logging_steps),
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        prediction_loss_only=True,
        ddp_find_unused_parameters=False if args.local_rank >= 0 else None,
    )

    trainer = HFTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("[done] training complete")


if __name__ == "__main__":
    main()
