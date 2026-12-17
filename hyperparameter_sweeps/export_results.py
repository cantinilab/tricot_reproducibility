"""Export the stored hyperparameter-sweep evaluations from W&B to compact CSVs."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd
import wandb


SWEEP_DIR = Path(__file__).resolve().parent
ROOT = SWEEP_DIR.parent
sys.path.insert(0, str(ROOT))

from src.paper_results import config_value, flatten_real_result


ENTITY = "clementw-institut-pasteur"
PROJECTS = {
    "grid": "TRICOT_hyperparam_sensitivity",
    "eps": "TRICOT_eps0eps1_sensitivity",
    "zero": "TRICOT_uniform_zero_init_controls",
}
OUTPUT_NAMES = {
    "grid": "hyperparameter_grid",
    "eps": "eps0_eps1",
    "zero": "zero_init",
}
DATASETS = {"BCellDonor1", "CADstanford"}
SEEDS = {8686, 2222, 2323}
REFERENCE_COSTS = {"geodesic", "geodesic_full", "euclidean"}
GRID_EPSILONS = {0.1, 1.0, 3.0, 6.0, 12.0, 24.0}
GRID_GAMMAS = {0.1, 0.25, 0.5, 1.0, 2.0, 6.0}
RESULT_FILE = "temporal_eval/results.pkl"
CACHE = ROOT / ".wandb_cache" / "hyperparameter_sweeps"
DATA = SWEEP_DIR / "data"

METRIC_COLUMNS = [
    "run_id",
    "run_name",
    "dataset",
    "experiment_seed",
    "sign",
    "level",
    "tf",
    "gt",
    "tp",
    "transition",
    "auprc_ratio_AP",
    "random_auprc",
    "auprc",
    "precision_in_top_0p1pct",
    "precision_in_top_1pct",
    "precision_in_top_5pct",
    "frac_true_in_top_0p1pct",
    "frac_true_in_top_1pct",
    "frac_true_in_top_5pct",
]
ZERO_BASELINE_COLUMNS = ["random_precision_top_fraction", "n_candidates"]
CONFIG_COLUMNS = [
    "sensitivity_axis",
    "epsilon0",
    "epsilon1",
    "gamma",
    "lambda_eff",
    "reference_cost",
    "control",
    "condition",
]


def value(config: dict, key: str, default=None):
    result = config_value(config, key, default)
    if isinstance(result, dict) and "value" in result:
        return result["value"]
    return result


def number(config: dict, key: str):
    result = value(config, key)
    try:
        return float(result)
    except (TypeError, ValueError):
        return float("nan")


def run_metadata(run, study: str) -> dict:
    config = dict(run.config)
    epsilon0 = number(config, "model.params.epsilon0")
    epsilon1 = number(config, "model.params.epsilon1")
    gamma = number(config, "model.params.gamma")
    reference_cost = value(config, "model.params.reference_plan_type")
    control = value(config, "control")
    condition = None
    if study == "zero":
        condition = f"{reference_cost} zero init"
    return {
        "run_id": run.id,
        "run_name": getattr(run, "name", run.id),
        "state": run.state,
        "created_at": run.created_at,
        "dataset": value(config, "dataset"),
        "experiment_seed": value(config, "experiment_seed"),
        "sensitivity_axis": value(config, "sensitivity_axis"),
        "epsilon0": epsilon0,
        "epsilon1": epsilon1,
        "gamma": gamma,
        "lambda_eff": epsilon1 * gamma,
        "reference_cost": reference_cost,
        "control": control,
        "condition": condition,
        "url": run.url,
        "_run": run,
    }


def selected_runs(api: wandb.Api, study: str) -> pd.DataFrame:
    project = PROJECTS[study]
    rows = [
        run_metadata(run, study)
        for run in api.runs(
            f"{ENTITY}/{project}",
            filters={"state": "finished"},
            per_page=200,
        )
    ]
    frame = pd.DataFrame(rows)
    frame = frame[
        frame["dataset"].isin(DATASETS)
        & frame["experiment_seed"].isin(SEEDS)
    ].copy()

    if study == "grid":
        frame = frame[
            frame["reference_cost"].isin(REFERENCE_COSTS)
            & frame["epsilon0"].isin(GRID_EPSILONS)
            & frame["gamma"].isin(GRID_GAMMAS)
        ]
        keys = [
            "dataset",
            "experiment_seed",
            "reference_cost",
            "epsilon0",
            "gamma",
        ]
    elif study == "eps":
        frame = frame[frame["reference_cost"].eq("geodesic")]
        keys = [
            "dataset",
            "experiment_seed",
            "sensitivity_axis",
            "epsilon0",
            "epsilon1",
            "gamma",
        ]
    else:
        frame = frame[
            frame["control"].eq("zero_init")
            & frame["reference_cost"].isin({"geodesic", "diffuse"})
            & frame["epsilon1"].eq(12.0)
            & frame["gamma"].eq(0.5)
            & (
                frame["reference_cost"].eq("diffuse")
                | frame["epsilon0"].eq(12.0)
            )
        ]
        keys = ["dataset", "experiment_seed", "reference_cost"]

    def has_result(run) -> bool:
        cached = CACHE / project / run.id / RESULT_FILE
        return cached.is_file() or any(
            file.name == RESULT_FILE for file in run.files()
        )

    frame = frame[frame["_run"].map(has_result)]
    return (
        frame.sort_values("created_at")
        .drop_duplicates(keys, keep="last")
        .reset_index(drop=True)
    )


def load_result(run, project: str) -> dict:
    run_dir = CACHE / project / run.id
    path = run_dir / RESULT_FILE
    if not path.is_file():
        run_dir.mkdir(parents=True, exist_ok=True)
        remote = next((file for file in run.files() if file.name == RESULT_FILE), None)
        if remote is None:
            raise FileNotFoundError(f"{run.id}: {RESULT_FILE} is missing")
        remote.download(root=str(run_dir), replace=True)
    with path.open("rb") as handle:
        return pickle.load(handle)


def select_metric_rows(
    frame: pd.DataFrame, include_temporal: bool, include_top_fraction_baselines: bool
) -> pd.DataFrame:
    total = frame["tp"].astype(str).eq("total")
    signed = (
        frame["sign"].eq("signed")
        & frame["level"].eq("full")
        & frame["gt"].eq("union")
        & total
    )
    per_tf = (
        frame["sign"].eq("all")
        & frame["level"].eq("per_tf")
        & frame["gt"].eq("union")
        & total
    )
    temporal = (
        frame["sign"].eq("all")
        & frame["level"].eq("subnetwork")
        & frame["gt"].isin(
            {"early_only_all", "late_only_all", "early_only", "late_only"}
        )
        & ~total
    )
    selected = signed | per_tf
    if include_temporal:
        selected |= temporal
    columns = METRIC_COLUMNS + (
        ZERO_BASELINE_COLUMNS if include_top_fraction_baselines else []
    )
    return frame.loc[selected, columns].copy()


def export_study(api: wandb.Api, study: str) -> None:
    project = PROJECTS[study]
    metadata = selected_runs(api, study)
    frames = []
    for index, row in metadata.iterrows():
        run = row["_run"]
        result = load_result(run, project)
        frame = select_metric_rows(
            flatten_real_result(run, result),
            include_temporal=study != "zero",
            include_top_fraction_baselines=study == "zero",
        )
        for column in CONFIG_COLUMNS:
            frame[column] = row[column]
        frames.append(frame)
        if (index + 1) % 50 == 0 or index + 1 == len(metadata):
            print(f"{study}: {index + 1}/{len(metadata)}")

    DATA.mkdir(exist_ok=True)
    name = OUTPUT_NAMES[study]
    pd.concat(frames, ignore_index=True).to_csv(
        DATA / f"{name}.csv.gz", index=False
    )
    manifest = metadata.drop(columns="_run").copy()
    manifest.insert(0, "project", project)
    manifest.insert(0, "entity", ENTITY)
    manifest["source_file"] = RESULT_FILE
    manifest.sort_values(
        ["dataset", "reference_cost", "experiment_seed", "created_at"]
    ).to_csv(DATA / f"{name}_manifest.csv", index=False)
    print(
        f"Saved {len(metadata)} runs to {DATA / f'{name}.csv.gz'} and its manifest."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "study",
        choices=("all", "grid", "eps", "zero"),
        nargs="?",
        default="all",
    )
    study = parser.parse_args().study
    selection = PROJECTS if study == "all" else [study]
    api = wandb.Api(timeout=180)
    for study in selection:
        export_study(api, study)


if __name__ == "__main__":
    main()
