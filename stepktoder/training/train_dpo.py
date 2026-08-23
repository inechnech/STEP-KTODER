from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset

from .defaults import (
    ADAM_BETA1,
    ADAM_BETA2,
    BETA,
    DPO_LEARNING_RATE,
    GRADIENT_ACCUMULATION_STEPS,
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


def preprocess_side(
    tokenizer,
    prompt: str,
    answer: str,
    system_prompt: str,
    max_length: int,
) -> dict[str, Any] | None:
    answer_ids = tokenizer(answer, add_special_tokens=False).get("input_ids") or []
    if not answer_ids:
        return None
    full_ids, prompt_ids = build_full_and_prompt_ids(tokenizer, prompt, answer, system_prompt)
    answer_start = len(prompt_ids)
    if len(full_ids) > max_length:
        overflow = len(full_ids) - max_length
        if overflow >= answer_start:
            return None
        full_ids = full_ids[overflow:]
        answer_start -= overflow
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "answer_start": answer_start,
        "answer_len": len(answer_ids),
    }


def preprocess_record(
    record: dict[str, Any], tokenizer, system_prompt: str, max_length: int
) -> dict[str, Any] | None:
    prompt = str(record.get("prompt") or "")
    chosen = preprocess_side(
        tokenizer, prompt, str(record.get("chosen") or ""), system_prompt, max_length
    )
    rejected = preprocess_side(
        tokenizer, prompt, str(record.get("rejected") or ""), system_prompt, max_length
    )
    if chosen is None or rejected is None:
        return None
    output: dict[str, Any] = {}
    for prefix, side in (("chosen", chosen), ("rejected", rejected)):
        for key, value in side.items():
            output[f"{prefix}_{key}"] = value
    return output


@dataclass
class DPOCollator:
    tokenizer: Any

    def _pad(self, features: list[dict[str, Any]], side: str) -> dict[str, torch.Tensor]:
        ids_key = f"{side}_input_ids"
        mask_key = f"{side}_attention_mask"
        max_length = max(len(feature[ids_key]) for feature in features)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        input_ids = []
        attention_masks = []
        for feature in features:
            ids = list(feature[ids_key])
            mask = list(feature[mask_key])
            padding = max_length - len(ids)
            input_ids.append(ids + [pad_id] * padding)
            attention_masks.append(mask + [0] * padding)
        return {
            ids_key: torch.tensor(input_ids, dtype=torch.long),
            mask_key: torch.tensor(attention_masks, dtype=torch.long),
            f"{side}_answer_start": torch.tensor(
                [int(feature[f"{side}_answer_start"]) for feature in features], dtype=torch.long
            ),
            f"{side}_answer_len": torch.tensor(
                [int(feature[f"{side}_answer_len"]) for feature in features], dtype=torch.long
            ),
        }

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {**self._pad(features, "chosen"), **self._pad(features, "rejected")}


class DPOLoss(torch.nn.Module):
    def __init__(self, model, beta: float):
        super().__init__()
        self.model = model
        self.beta = float(beta)

    @staticmethod
    def _token_logps(
        logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous().to(shift_logits.dtype)
        vocab_size = shift_logits.size(-1)
        losses = F.cross_entropy(
            shift_logits.view(-1, vocab_size), shift_labels.view(-1), reduction="none"
        )
        return -losses.view_as(shift_labels) * shift_mask

    def _policy_and_reference(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        policy = model(input_ids=input_ids, attention_mask=attention_mask)
        policy_logps = self._token_logps(policy.logits, input_ids, attention_mask)
        del policy

        adapter_owner = model.module if hasattr(model, "module") else model
        with torch.no_grad():
            if hasattr(adapter_owner, "disable_adapter"):
                with adapter_owner.disable_adapter():
                    reference = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                reference = model(input_ids=input_ids, attention_mask=attention_mask)
        reference_logps = self._token_logps(reference.logits, input_ids, attention_mask)
        del reference
        return policy_logps, reference_logps

    @staticmethod
    def _answer_logratio(
        policy_logps: torch.Tensor,
        reference_logps: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        ratios = []
        for index in range(policy_logps.size(0)):
            start = max(0, int(starts[index].item()) - 1)
            end = min(policy_logps.size(1), start + int(lengths[index].item()))
            ratios.append(
                (policy_logps[index, start:end] - reference_logps[index, start:end]).sum()
            )
        return torch.stack(ratios)

    def forward(self, batch: dict[str, torch.Tensor], model=None) -> torch.Tensor:
        model = model if model is not None else self.model
        chosen_policy, chosen_reference = self._policy_and_reference(
            model, batch["chosen_input_ids"], batch["chosen_attention_mask"]
        )
        rejected_policy, rejected_reference = self._policy_and_reference(
            model, batch["rejected_input_ids"], batch["rejected_attention_mask"]
        )
        chosen_ratio = self._answer_logratio(
            chosen_policy,
            chosen_reference,
            batch["chosen_answer_start"],
            batch["chosen_answer_len"],
        )
        rejected_ratio = self._answer_logratio(
            rejected_policy,
            rejected_reference,
            batch["rejected_answer_start"],
            batch["rejected_answer_len"],
        )
        return -F.logsigmoid(self.beta * (chosen_ratio - rejected_ratio)).mean()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the outcome-level DPO baseline with LoRA.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--lora-r", type=int, default=LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT)
    parser.add_argument("--lora-target-modules", default=LORA_TARGET_MODULES)
    parser.add_argument("--learning-rate", type=float, default=DPO_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--adam-beta1", type=float, default=ADAM_BETA1)
    parser.add_argument("--adam-beta2", type=float, default=ADAM_BETA2)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--num-train-epochs", type=float, default=NUM_TRAIN_EPOCHS)
    parser.add_argument("--per-device-train-batch-size", type=int, default=PER_DEVICE_BATCH_SIZE)
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, default=GRADIENT_ACCUMULATION_STEPS
    )
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--min-lr-ratio", type=float, default=MIN_LR_RATIO)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=-1)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    args.local_rank = local_rank
    if local_rank >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.output_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": local_rank} if local_rank >= 0 else "auto",
        attn_implementation="sdpa",
    )

    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                module.strip() for module in args.lora_target_modules.split(",") if module.strip()
            ],
        ),
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    def row_generator():
        with open(args.dataset, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("chosen") or not row.get("rejected"):
                    continue
                yield {
                    "prompt": str(row.get("prompt") or ""),
                    "chosen": str(row["chosen"]),
                    "rejected": str(row["rejected"]),
                }

    dataset = Dataset.from_generator(row_generator)

    def map_record(record: dict[str, Any]) -> dict[str, Any]:
        output = preprocess_record(record, tokenizer, DEFAULT_SYSTEM_PROMPT, args.max_length)
        if output is None:
            return {
                "chosen_input_ids": [0],
                "chosen_attention_mask": [0],
                "chosen_answer_start": 0,
                "chosen_answer_len": 0,
                "rejected_input_ids": [0],
                "rejected_attention_mask": [0],
                "rejected_answer_start": 0,
                "rejected_answer_len": 0,
                "_drop": True,
            }
        output["_drop"] = False
        return output

    dataset = dataset.map(map_record, remove_columns=dataset.column_names)
    dataset = dataset.filter(lambda row: not row["_drop"])
    dataset = dataset.shuffle(seed=args.seed)
    print(f"[data] train size: {len(dataset)}")

    dpo_loss = DPOLoss(model, args.beta)

    class DPOTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss = dpo_loss(inputs, model=model)
            return (loss, None) if return_outputs else loss

        def create_scheduler(self, num_training_steps: int, optimizer=None):
            optimizer = optimizer or self.optimizer
            if optimizer is None:
                raise ValueError("Optimizer must be created before scheduler")

            def lr_lambda(step: int) -> float:
                if args.warmup_steps > 0 and step < args.warmup_steps:
                    return step / max(1, args.warmup_steps)
                denominator = max(1, num_training_steps - args.warmup_steps)
                progress = min(1.0, max(0.0, (step - args.warmup_steps) / denominator))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            return self.lr_scheduler

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        seed=args.seed,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_eps,
        optim="adamw_torch",
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        fp16=False,
        logging_steps=args.logging_steps,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False if local_rank >= 0 else None,
    )
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DPOCollator(tokenizer),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
