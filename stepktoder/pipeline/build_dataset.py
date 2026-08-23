from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from datasets import load_from_disk


def iter_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc


def load_training_dataset(path: str):
    dataset = load_from_disk(path)
    if hasattr(dataset, "keys") and "train" in dataset:
        return dataset["train"]
    return dataset


def module_code(functions: list[dict[str, Any]]) -> str:
    blocks = [textwrap.dedent(str(item.get("code") or "")).rstrip() for item in functions]
    blocks = [block for block in blocks if block]
    return "\n\n".join(blocks).strip() + ("\n" if blocks else "")


def normalize_steps(labels: Any, masks: Any) -> tuple[list[int | None], list[int]]:
    labels = list(labels) if isinstance(labels, list) else []
    masks = list(masks) if isinstance(masks, list) else []
    size = max(len(labels), len(masks))
    labels += [None] * (size - len(labels))
    masks += [0] * (size - len(masks))
    clean_labels: list[int | None] = []
    clean_masks: list[int] = []
    for label, mask in zip(labels, masks):
        valid_label = label is not None and int(label) in (0, 1)
        clean_labels.append(int(label) if valid_label else None)
        clean_masks.append(1 if int(mask or 0) == 1 and valid_label else 0)
    return clean_labels, clean_masks


def apply_minimum_supervision(
    labels: list[int | None], masks: list[int], minimum: int
) -> tuple[list[int | None], list[int], str]:
    observed = sum(mask == 1 and label in (0, 1) for label, mask in zip(labels, masks))
    if observed >= minimum:
        return labels, masks, "stepkto"
    return [None] * len(labels), [0] * len(masks), "fallback_kto"


def problem_uid(dataset_name: str, task_id: int) -> str:
    raw = f"{dataset_name}:{task_id}".encode()
    return hashlib.sha1(raw).hexdigest()


def dataset_prompt(dataset, task_id: int) -> str:
    try:
        return str(dataset[task_id].get("question") or "")
    except (IndexError, KeyError, TypeError):
        return ""


def build_reference_rows(
    dataset_name: str,
    unit_tests_path: str,
    dataset,
    minimum_steps: int,
) -> Iterable[dict[str, Any]]:
    for row in iter_jsonl(unit_tests_path):
        if row.get("task_id") is None:
            continue
        task_id = int(row["task_id"])
        functions = list(row.get("parsed_functions") or [])
        answer = module_code(functions)
        if not answer:
            continue
        names = [str(function.get("name") or "") for function in functions]
        labels = [1 if function.get("has_valid_test") else None for function in functions]
        masks = [1 if function.get("has_valid_test") else 0 for function in functions]
        labels, masks = normalize_steps(labels, masks)
        labels, masks, train_mode = apply_minimum_supervision(labels, masks, minimum_steps)
        yield {
            "source": "reference",
            "dataset_name": dataset_name,
            "problem_uid": problem_uid(dataset_name, task_id),
            "task_id": task_id,
            "prompt": dataset_prompt(dataset, task_id),
            "answer": answer,
            "outcome_label": 1,
            "outcome_reason": None,
            "step_names": names,
            "step_labels": labels,
            "step_masks": masks,
            "train_mode": train_mode,
        }


def build_candidate_rows(
    dataset_name: str,
    validated_path: str,
    dataset,
    minimum_steps: int,
) -> Iterable[dict[str, Any]]:
    for row in iter_jsonl(validated_path):
        if row.get("task_id") is None:
            continue
        task_id = int(row["task_id"])
        answer = str(row.get("answer") or "")
        if not answer:
            continue
        labels, masks = normalize_steps(
            row.get("step_labels_local"),
            row.get("step_masks_local", row.get("step_masks")),
        )
        labels, masks, train_mode = apply_minimum_supervision(labels, masks, minimum_steps)
        prompt = str(row.get("prompt") or dataset_prompt(dataset, task_id))
        output = {
            "source": "on_policy",
            "dataset_name": dataset_name,
            "problem_uid": problem_uid(dataset_name, task_id),
            "task_id": task_id,
            "prompt": prompt,
            "answer": answer,
            "outcome_label": int(row.get("outcome_label", 0)),
            "outcome_reason": row.get("outcome_reason"),
            "step_names": list(row.get("step_names") or []),
            "step_labels": labels,
            "step_masks": masks,
            "train_mode": train_mode,
        }
        for key in ("candidate_index", "difficulty"):
            if key in row:
                output[key] = row[key]
        yield output


def write_jsonl(path: str, rows: Iterable[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the conflict-preserving Step-KTO JSONL datasets."
    )
    taco = parser.add_argument_group("TACO inputs")
    taco.add_argument("--taco-dataset", required=True)
    taco.add_argument("--taco-unit-tests", required=True)
    taco.add_argument("--taco-candidates", required=True)

    apps = parser.add_argument_group("APPS inputs")
    apps.add_argument("--apps-dataset", required=True)
    apps.add_argument("--apps-unit-tests", required=True)
    apps.add_argument("--apps-candidates", required=True)

    parser.add_argument("--with-references-output", required=True)
    parser.add_argument("--on-policy-output", required=True)
    parser.add_argument("--min-supervised-steps", type=int, default=2)
    args = parser.parse_args()

    if args.min_supervised_steps < 0:
        raise ValueError("--min-supervised-steps must be non-negative")

    sources = [
        ("TACO", args.taco_dataset, args.taco_unit_tests, args.taco_candidates),
        ("APPS", args.apps_dataset, args.apps_unit_tests, args.apps_candidates),
    ]
    reference_rows: list[dict[str, Any]] = []
    on_policy_rows: list[dict[str, Any]] = []
    for name, dataset_path, unit_tests_path, candidates_path in sources:
        dataset = load_training_dataset(dataset_path)
        reference_rows.extend(
            build_reference_rows(
                name,
                unit_tests_path,
                dataset,
                args.min_supervised_steps,
            )
        )
        on_policy_rows.extend(
            build_candidate_rows(
                name,
                candidates_path,
                dataset,
                args.min_supervised_steps,
            )
        )

    rows = reference_rows + on_policy_rows
    write_jsonl(args.with_references_output, rows)
    write_jsonl(args.on_policy_output, on_policy_rows)

    counts = Counter((row["source"], row["train_mode"]) for row in rows)
    breakdown: dict[str, dict[str, int]] = {}
    for (source, train_mode), count in counts.items():
        breakdown.setdefault(source, {})[train_mode] = count
    print(json.dumps({"rows": len(rows), "breakdown": breakdown}, indent=2))


if __name__ == "__main__":
    main()
