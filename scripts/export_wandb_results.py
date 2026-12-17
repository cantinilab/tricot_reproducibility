"""Download the frozen W&B results once and save the paper-ready CSV files."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd
import wandb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paper_results import (
    METHODS,
    complete_sweep_runs,
    config_value,
    flatten_boolode_run,
    flatten_real_result,
    method_name,
    rank_breakdown_rows,
    select_real_rows,
)


ENTITY = "clementw-institut-pasteur"
CACHE = ROOT / ".wandb_cache"

REAL_PROJECTS = {
    "bcell": ("Benchmark_9May26_BCellDonor1", "BCellDonor1"),
    "cad": ("Benchmark_9May26_CADstanford", "CADstanford"),
}

BOOL_ODE_PROJECTS = {
    "Nt": "Benchmark_17May26_BoolODE_Nt",
    "Nc": "Benchmark_17May26_BoolODE_Nc",
    "dropout": "Benchmark_17May26_BoolODE_dropout",
}

BOOL_ODE_SWEEP_VALUES = {
    "Nt": (3, 5, 10, 15, 20),
    "Nc": (500, 2000, 10000, 25000, 50000),
    "dropout": (0, 50, 70, 90),
}


def _fetch_runs(api: wandb.Api, project: str, filters: dict) -> list:
    runs = []
    for run in api.runs(
        f"{ENTITY}/{project}", filters=filters, per_page=200
    ):
        runs.append(run)
        if len(runs) % 500 == 0:
            print(f"{project}: fetched {len(runs)} runs", flush=True)
    return runs


def _manifest_row(run, project: str) -> dict:
    config = dict(run.config)
    return {
        "entity": ENTITY,
        "project": project,
        "run_id": run.id,
        "run_name": getattr(run, "name", run.id),
        "state": run.state,
        "dataset": config_value(config, "dataset"),
        "method": method_name(config, getattr(run, "name", run.id)),
        "seed": config_value(config, "seed"),
        "experiment_seed": config_value(config, "experiment_seed"),
        "Nt": config_value(config, "Nt"),
        "Nc": config_value(config, "Nc"),
        "dropout": config_value(config, "dropout"),
        "url": run.url,
    }


def _download_pickle(run, dataset_key: str) -> tuple[dict, str]:
    destination = CACHE / dataset_key / run.id
    path = destination / "temporal_eval" / "results.pkl"
    if not path.is_file():
        destination.mkdir(parents=True, exist_ok=True)
        source = next(
            (file for file in run.files() if file.name == "temporal_eval/results.pkl"),
            None,
        )
        if source is None:
            raise FileNotFoundError(f"{run.id}: temporal_eval/results.pkl is missing")
        source.download(root=str(destination), replace=True)
    with path.open("rb") as handle:
        return pickle.load(handle), "temporal_eval/results.pkl"


def export_real(api: wandb.Api) -> None:
    for key, (project, dataset) in REAL_PROJECTS.items():
        output = ROOT / "benchmark_results" / key
        filters = {
            "state": {"$in": ["finished"]},
            "config.dataset": {"$in": [dataset]},
        }
        runs = _fetch_runs(api, project, filters)
        metrics = []
        contributions = []
        manifest = []
        for index, run in enumerate(runs, start=1):
            result, source_file = _download_pickle(run, key)
            metrics.append(select_real_rows(flatten_real_result(run, result), dataset))
            contributions.append(rank_breakdown_rows(run, result))
            row = _manifest_row(run, project)
            row["source_file"] = source_file
            manifest.append(row)
            print(f"{key}: {index}/{len(runs)} {run.id}")

        pd.concat(metrics, ignore_index=True).to_csv(output / "metrics.csv.gz", index=False)
        pd.concat(contributions, ignore_index=True).to_csv(output / "topk_tf_contributions.csv.gz", index=False)
        pd.DataFrame(manifest).sort_values(["method", "experiment_seed"]).to_csv(output / "run_manifest.csv", index=False)


def _write_boolode_manifest(output: Path) -> None:
    manifests = []
    for sweep_key, project in BOOL_ODE_PROJECTS.items():
        path = output / f"sweep_{sweep_key}_metrics.csv.gz"
        if not path.is_file():
            continue
        columns = [
            "run_id", "run_name", "dataset", "seed", "experiment_seed",
            "method", "Nt", "Nc", "dropout",
        ]
        manifest = pd.read_csv(path, usecols=columns).drop_duplicates("run_id")
        manifest.insert(0, "project", project)
        manifest.insert(0, "entity", ENTITY)
        manifest["url"] = (
            "https://wandb.ai/" + ENTITY + "/" + project + "/runs/" + manifest["run_id"]
        )
        manifests.append(manifest)
    if manifests:
        pd.concat(manifests, ignore_index=True).sort_values(
            ["project", "method", "dataset", "seed", "experiment_seed"]
        ).to_csv(output / "run_manifest.csv.gz", index=False)


def export_boolode(api: wandb.Api, sweep_keys=None) -> None:
    output = ROOT / "benchmark_results" / "boolODE"
    sweep_keys = set(sweep_keys or BOOL_ODE_PROJECTS)
    for sweep_key, project in BOOL_ODE_PROJECTS.items():
        if sweep_key not in sweep_keys:
            continue
        runs = []
        for value in BOOL_ODE_SWEEP_VALUES[sweep_key]:
            filters = {
                "state": {"$in": ["finished"]},
                "config.model.name": {"$nin": ["CardamomOT", "Marlene"]},
                f"config.{sweep_key}": value,
            }
            value_runs = _fetch_runs(api, project, filters)
            print(
                f"{project}: {sweep_key}={value}, {len(value_runs)} runs",
                flush=True,
            )
            runs.extend(value_runs)
        manifest = pd.DataFrame(_manifest_row(run, project) for run in runs)
        manifest = manifest[manifest["method"].isin(METHODS)].reset_index(drop=True)
        complete = complete_sweep_runs(manifest, sweep_key)
        keep_ids = set(complete["run_id"])
        selected_runs = [run for run in runs if run.id in keep_ids]
        frames = []
        for index, run in enumerate(selected_runs, start=1):
            frame = flatten_boolode_run(run)
            frame = frame[
                frame["subset"].eq("all")
                & frame["metric"].eq("auprc_ratio_AP")
            ]
            frames.append(frame)
            if index % 500 == 0 or index == len(selected_runs):
                print(f"BoolODE {sweep_key}: {index}/{len(selected_runs)}")

        sweep_frame = pd.concat(frames, ignore_index=True)
        sweep_frame.to_csv(output / f"sweep_{sweep_key}_metrics.csv.gz", index=False)

        if sweep_key == "Nt":
            main_ids = set(manifest.loc[manifest["Nt"].eq(10), "run_id"])
            main_runs = [run for run in runs if run.id in main_ids]
            main_frames = [flatten_boolode_run(run) for run in main_runs]
            pd.concat(main_frames, ignore_index=True).to_csv( output / "main_metrics.csv.gz", index=False)

    _write_boolode_manifest(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "part",
        choices=("all", "real", "boolode", "boolode-Nt", "boolode-Nc", "boolode-dropout"),
        nargs="?",
        default="all",
    )
    part = parser.parse_args().part
    api = wandb.Api(timeout=180)
    if part in {"all", "real"}:
        export_real(api)
    if part in {"all", "boolode"}:
        export_boolode(api)
    elif part.startswith("boolode-"):
        export_boolode(api, [part.removeprefix("boolode-")])


if __name__ == "__main__":
    main()

