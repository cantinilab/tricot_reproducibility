"""Freeze the test-case inputs used by the two interpretation notebooks."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd


DATASETS = {
    "bcell": 90_000,
    "cad": 158_324,
}


def transition_key(path: Path) -> tuple[int, int]:
    start, end = re.search(r"(\d+)_to_(\d+)", path.stem).groups()
    return int(start), int(end)


def export_dataset(source: Path, destination: Path, top_n: int) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    rows = []

    matrix_paths = sorted(
        source.glob("inferred_interaction_matrix_full_*_to_*.npy"),
        key=transition_key,
    )
    for matrix_path in matrix_paths:
        transition = re.search(r"(\d+_to_\d+)", matrix_path.stem).group(1)
        ranked_path = source / f"GeneGene_ranked_interactions_{transition}.csv"
        compact_path = destination / f"ranked_interactions_{transition}.csv.gz"

        ranked = pd.read_csv(ranked_path, nrows=top_n + 1)
        ranked = ranked.loc[ranked["rank"] <= top_n]
        ranked.to_csv(compact_path, index=False, compression="gzip")
        shutil.copy2(matrix_path, destination / matrix_path.name)

        rows.append(
            {
                "transition": transition,
                "top_n": top_n,
                "retained_edges": len(ranked),
                "matrix": matrix_path.name,
                "ranked_interactions": compact_path.name,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bcell-results", type=Path, required=True)
    parser.add_argument("--cad-results", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    args = parser.parse_args()

    for dataset, source in {
        "bcell": args.bcell_results,
        "cad": args.cad_results,
    }.items():
        destination = args.output_dir / dataset
        manifest = export_dataset(source, destination, DATASETS[dataset])
        pd.DataFrame(manifest).to_csv(destination / "manifest.csv", index=False)
        print(f"{dataset}: exported {len(manifest)} transitions to {destination}")


if __name__ == "__main__":
    main()
