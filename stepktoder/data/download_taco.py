import argparse
from pathlib import Path

from datasets import load_dataset


def download_taco_dataset(output_dir: str = "data/taco", split: str = "train"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading TACO dataset (split: {split})...")
    data_files = {
        "train": "hf://datasets/BAAI/TACO@main/ALL/train-*.parquet",
        "test": "hf://datasets/BAAI/TACO@main/ALL/test-*.parquet",
    }

    dataset = load_dataset("parquet", data_files=data_files, split=split)

    print("\nDataset loaded successfully!")
    print(f"Total samples: {len(dataset)}")
    print(f"Features: {dataset.features}")

    difficulty_counts = {}
    for sample in dataset:
        diff = sample.get("difficulty", "unknown")
        difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1

    print("\nSamples by difficulty:")
    for diff, count in sorted(difficulty_counts.items()):
        print(f"  {diff}: {count}")

    save_path = output_path / split
    dataset.save_to_disk(str(save_path))
    print(f"\nDataset saved to: {save_path}")

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Download TACO dataset")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/taco",
        help="Directory to save the dataset",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Dataset split to download",
    )
    args = parser.parse_args()
    download_taco_dataset(args.output_dir, args.split)


if __name__ == "__main__":
    main()
