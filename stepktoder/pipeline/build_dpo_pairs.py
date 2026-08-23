from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_rows(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create DPO pairs with a generated negative and either a generated "
            "positive or a validated reference fallback."
        )
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in load_rows(args.input):
        grouped[str(row.get("problem_uid") or f"{row.get('dataset_name')}:{row.get('task_id')}")].append(row)

    pairs = []
    stats: Counter[str] = Counter()
    for uid, rows in grouped.items():
        rejected = next(
            (
                row
                for row in rows
                if row.get("source") == "on_policy"
                and int(row.get("outcome_label", 0)) == 0
            ),
            None,
        )
        if rejected is None:
            stats["tasks_without_generated_negative"] += 1
            continue

        generated_positive = next(
            (
                row
                for row in rows
                if row.get("source") == "on_policy"
                and int(row.get("outcome_label", 0)) == 1
            ),
            None,
        )
        reference = next((row for row in rows if row.get("source") == "reference"), None)
        chosen = generated_positive or reference
        if chosen is None:
            stats["tasks_without_positive_or_reference"] += 1
            continue

        chosen_source = "generated" if generated_positive is not None else "reference"
        stats[f"chosen_{chosen_source}"] += 1
        pairs.append(
            {
                "problem_uid": uid,
                "dataset_name": chosen.get("dataset_name"),
                "task_id": chosen.get("task_id"),
                "prompt": chosen.get("prompt") or (reference or {}).get("prompt", ""),
                "chosen": chosen.get("answer", ""),
                "rejected": rejected.get("answer", ""),
                "chosen_source": chosen_source,
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "pairs": len(pairs),
                "problems_seen": len(grouped),
                **stats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
