from __future__ import annotations

import argparse
import ast
import json
import multiprocessing as mp
import resource
import textwrap
from collections import defaultdict
from pathlib import Path
from queue import Empty
from typing import Any

import numpy as np
from datasets import load_from_disk

from stepktoder.metrics.testing_util import run_test


def normalize_input_output(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    if isinstance(value, str):
        try:
            json.loads(value)
            return value
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(value)
                return json.dumps(parsed) if isinstance(parsed, (dict, list)) else "{}"
            except (ValueError, SyntaxError):
                return "{}"
    return "{}"


def module_code(functions: list[dict[str, Any]]) -> str:
    blocks = [textwrap.dedent(str(item.get("code") or "")).rstrip() for item in functions]
    blocks = [block for block in blocks if block]
    return "\n\n".join(blocks).strip() + ("\n" if blocks else "")


def load_rows(path: str) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix == ".jsonl":
        rows = []
        with source.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
                if row.get("task_id") is not None:
                    rows.append(row)
        return rows

    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("results", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError(f"Unsupported input format: {path}")
    rows = []
    for record in records:
        task_id = record.get("dataset_index", record.get("task_id", record.get("problem_id")))
        if task_id is None:
            continue
        if record.get("parsed_functions") is not None:
            answer = module_code(list(record.get("parsed_functions") or []))
        else:
            answer = str(record.get("answer", record.get("output", "")) or "")
        rows.append(
            {
                "task_id": int(task_id),
                "answer": answer,
                "legacy_row": record,
            }
        )
    return rows


def limit_memory(max_memory_gb: int) -> None:
    if max_memory_gb <= 0:
        return
    maximum = max_memory_gb * 1024**3
    try:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (maximum, hard))
    except (ValueError, OSError):
        pass


def worker(
    sample: dict[str, Any],
    answer: str,
    max_memory_gb: int,
    queue: mp.Queue,
) -> None:
    try:
        limit_memory(max_memory_gb)
        queue.put(run_test(sample, test=answer))
    except MemoryError:
        queue.put([-3])
    except Exception:
        queue.put([-2])


def check_correctness(
    sample: dict[str, Any],
    answer: str,
    timeout: int,
    max_memory_gb: int,
) -> list[Any]:
    queue: mp.Queue = mp.Queue(maxsize=1)
    process = mp.Process(target=worker, args=(sample, answer, max_memory_gb, queue))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join(1)
        return [-1]
    try:
        result = queue.get_nowait()
    except Empty:
        return [-2]
    return normalize_result(result)


def normalize_result(result: Any) -> list[Any]:
    if not isinstance(result, list):
        result = [result]
    normalized = []
    for value in result:
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, np.ndarray):
            value = value.tolist()
        normalized.append(value)
    return normalized


def passed(results: list[Any]) -> bool:
    return bool(results) and all(value is True or value == 1 for value in results)


def outcome_reason(results: list[Any]) -> str | None:
    if passed(results):
        return None
    if any(value == -1 for value in results):
        return "timeout"
    if any(value == -3 for value in results):
        return "oom"
    if any(value == -2 for value in results):
        return "runtime_error"
    if any(value == -4 for value in results):
        return "compile_error"
    return "wrong_answer"


def row_key(row: dict[str, Any], index: int) -> tuple[Any, ...]:
    return (
        int(row.get("task_id", -1)),
        row.get("candidate_index"),
        index if row.get("candidate_index") is None else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attach official TACO/APPS outcome labels to decomposition or candidate rows."
    )
    parser.add_argument("input")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--results-output", default="")
    parser.add_argument("--global-timeout", type=int, default=15)
    parser.add_argument("--max-memory-gb", type=int, default=24)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    rows = load_rows(args.input)
    dataset = load_from_disk(args.dataset_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results_output = (
        Path(args.results_output)
        if args.results_output
        else output.with_name(output.stem + "_results.json")
    )

    validated: list[dict[str, Any]] = []
    completed: set[tuple[Any, ...]] = set()
    if output.exists() and not args.no_resume:
        with output.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                validated.append(row)
                completed.add(row_key(row, index))
    elif output.exists():
        output.unlink()

    mode = "a" if validated else "w"
    with output.open(mode, encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            key = row_key(row, index)
            if key in completed:
                continue
            task_id = int(row["task_id"])
            sample = dict(dataset[task_id])
            sample["input_output"] = normalize_input_output(sample.get("input_output"))
            results = check_correctness(
                sample,
                str(row.get("answer") or ""),
                args.global_timeout,
                args.max_memory_gb,
            )
            output_row = dict(row)
            output_row["official_test_results"] = results
            output_row["outcome_label"] = int(passed(results))
            output_row["outcome_reason"] = outcome_reason(results)
            output_row["official_pass"] = bool(passed(results))
            validated.append(output_row)
            handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
            handle.flush()

    grouped: dict[int, list[list[Any]]] = defaultdict(list)
    for row in validated:
        grouped[int(row["task_id"])].append(list(row.get("official_test_results") or []))
    payload = {
        "results": {
            str(task_id): {
                "test_results": task_results,
                "passed": any(passed(result) for result in task_results),
            }
            for task_id, task_results in grouped.items()
        }
    }
    results_output.parent.mkdir(parents=True, exist_ok=True)
    with results_output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Validated {len(validated)} rows -> {output}")
    print(f"Task results -> {results_output}")


if __name__ == "__main__":
    main()
