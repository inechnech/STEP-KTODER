import argparse
import json
from pathlib import Path

from datasets import load_dataset


def is_function_based(sample):
    """Check if sample is function-based (has fn_name or starter_code)."""
    starter = (sample.get("starter_code") or "").strip()
    io_raw = sample.get("input_output", "")
    fn_name = None
    if io_raw:
        try:
            io = json.loads(io_raw) if isinstance(io_raw, str) else io_raw
            fn_name = io.get("fn_name")
        except (json.JSONDecodeError, TypeError):
            pass
    return bool(fn_name) or bool(starter)


def has_tests(sample):
    """Check if sample has test cases in input_output."""
    io_raw = sample.get("input_output", "")
    if not io_raw:
        return False
    try:
        io = json.loads(io_raw) if isinstance(io_raw, str) else io_raw
        return bool(io.get("inputs") or io.get("outputs"))
    except (json.JSONDecodeError, TypeError):
        return False


def has_solutions(sample):
    """Check if sample has at least one solution."""
    sols_raw = sample.get("solutions", "")
    if not sols_raw:
        return False
    try:
        sols = json.loads(sols_raw) if isinstance(sols_raw, str) else sols_raw
        return isinstance(sols, list) and len(sols) > 0
    except (json.JSONDecodeError, TypeError):
        return False


def download_apps_dataset(output_dir: str = "data/apps", split: str = "train"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading APPS dataset (split: {split})...")
    dataset = load_dataset("codeparrot/apps", split=split, trust_remote_code=True)

    print(f"\nDataset loaded: {len(dataset)} samples")

    if split == "train":
        before = len(dataset)
        dataset = dataset.filter(
            lambda s: is_function_based(s) and has_tests(s) and has_solutions(s),
            desc="Filtering function-based with tests+solutions",
        )
        print(f"Filtered: {before} -> {len(dataset)} (kept function-based with tests + solutions)")

        from collections import Counter

        diff_counts = Counter(s.get("difficulty", "unknown") for s in dataset)
        print(f"By difficulty: {dict(sorted(diff_counts.items()))}")

    save_path = output_path / split
    dataset.save_to_disk(str(save_path))
    print(f"Saved to: {save_path}")

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Download APPS dataset")
    parser.add_argument("--output-dir", type=str, default="data/apps")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    args = parser.parse_args()

    download_apps_dataset(args.output_dir, args.split)


if __name__ == "__main__":
    main()
