from __future__ import annotations

import gc
import os
import time
import traceback
from pathlib import Path

import numpy as np
import omegaconf
import torch
import wandb
from flatten_dict import flatten

from src.benchmark.artifacts import (
    save_boolode_matrix_images_zip,
    save_full_matrices,
    save_rankings,
    save_runtime_summary,
)
from src.benchmark.evaluate import evaluate_benchmark
from src.benchmark.modeling import build_prediction_bundle, instantiate_model
from src.datasets.BCellDonor import (
    BCellDonor1,
    BCellDonor1Testcase,
)
from src.datasets.BeelineBoolODE import BeelineBoolODE
from src.datasets.CADstanford import CADstanford, CADstanfordTestcase


BOOL_ODE_DATASETS = {"GSD", "HSC", "mCAD", "VSC", "GSD50K", "HSC50K", "mCAD50K", "VSC50K"}
REAL_DATASETS = {
    "BCellDonor1": BCellDonor1,
    "CADstanford": CADstanford,
    "BCellDonor1Testcase": BCellDonor1Testcase,
    "CADstanfordTestcase": CADstanfordTestcase,
}
ACTIVE_DATASETS = BOOL_ODE_DATASETS | REAL_DATASETS.keys()


def choose_device(requested: str | None) -> str:
    if requested in ("cuda", "gpu"):
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda"
        raise RuntimeError(
            "Requested CUDA device but no GPU is visible to this process. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}, "
            f"device_count={torch.cuda.device_count()}"
        )
    return "cpu"


def instantiate_dataset(
    dataset_name: str,
    base_dir: str,
    seed=None,
    dropout=None,
    Nt=None,
    Nc=None,
):
    if dataset_name in BOOL_ODE_DATASETS:
        return BeelineBoolODE(base_dir=base_dir, model=dataset_name, seed=seed, dropout=dropout, Nt=Nt, Nc=Nc)
    return REAL_DATASETS[dataset_name](base_dir=base_dir)


def run_experiment(cfg):
    exit_code = 0
    run = None

    try:
        dataset_name = str(cfg.dataset)
        if dataset_name not in ACTIVE_DATASETS:
            raise ValueError(f"Unsupported dataset '{dataset_name}'. Active datasets: {sorted(ACTIVE_DATASETS)}")

        device = choose_device(cfg.get("device", None))

        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        run = wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            config=flatten(
                omegaconf.OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
                reducer="dot",
            ),
            name=f"{cfg.model.name}_{dataset_name}",
            mode=os.environ.get("WANDB_MODE"),
            settings=wandb.Settings(init_timeout=int(cfg.wandb.get("init_timeout", 300))),
        )

        model_name = cfg.model.name
        model_params = dict(cfg.model.get("params", {}))
        experiment_seed = cfg.experiment_seed

        # TRICOT creates its tensors and trainer during model construction.
        if model_name == "iOTModel":
            model_params["device"] = device

        np.random.seed(experiment_seed)
        torch.manual_seed(experiment_seed)

        dataset = instantiate_dataset(
            dataset_name,
            cfg.base_dir,
            seed=cfg.get("seed"),
            dropout=cfg.get("dropout", 0),
            Nt=cfg.get("Nt"),
            Nc=cfg.get("Nc"),
        )
        print(f"Instantiated dataset '{dataset_name}'")

        train_infer_start = time.perf_counter()
        print("Starting training + inference timer...")
        
        print(f"Instantiating model '{model_name}' with params {model_params} on device '{device}'")
        model = instantiate_model(model_name, dataset, model_params, experiment_seed=experiment_seed)

        print("Model training")
        model.train()

        print("Infer interactions")
        model.infer_interaction_matrix()

        train_infer_time_s = time.perf_counter() - train_infer_start
        runtime = {"train_infer_time_s": float(train_infer_time_s)}
        wandb.log({"runtime/train_infer_time_s": runtime["train_infer_time_s"]})
        run_dir = Path.cwd()
        save_runtime_summary(run_dir, runtime)

        bundle = build_prediction_bundle(model, dataset_name, model_name)
        print(f"Captured inferred interaction matrices: {len(bundle.matrices)} TP(s); shape {bundle.matrices[0].shape}")

        save_full_matrices(bundle, run_dir)
        save_rankings(
            bundle,
            "GeneGene",
            run_dir,
            save_csv=dataset.is_testcase or cfg.save_interactions_csv,
            tf_set=dataset.TF_set,
        )

        if dataset_name in BOOL_ODE_DATASETS:
            save_boolode_matrix_images_zip(bundle, run_dir)

        if dataset.is_testcase:
            print("[Testcase] Saved raw artifacts and skipped benchmark evaluation.")
        else:
            evaluate_benchmark(
                dataset=dataset,
                bundle=bundle,
                dataset_name=dataset_name,
                run_dir=str(run_dir),
            )

        del model
        del dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except BaseException:
        traceback.print_exc()
        exit_code = 1
        raise
    finally:
        if run is not None:
            wandb.run.summary["__status"] = "failed" if exit_code else "success"
            wandb.finish(exit_code=exit_code)
