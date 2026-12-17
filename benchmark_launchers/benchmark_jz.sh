#!/bin/bash

# Jean Zay launcher for the GPU-only iOT benchmark.
# This keeps the active JZ Hydra config explicit and only overrides timeout plus
# the dataset/model-specific parameters that differ from the config defaults.

BENCHMARK_LAUNCHER_NAME="benchmarkJZ"
source benchmark_launchers/common.sh

SUBMIT_GRACE_SECONDS=120


### Real datasets on JZ GPU

python run_benchmark_time_experiments.py --config-name=expe_configs_jz --multirun \
  dataset=BCellDonor1 \
  model.name=iOTModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.timeout_min=600 \
  device=cuda \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_jz --multirun \
  dataset=CADstanford \
  model.name=iOTModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.timeout_min=600 \
  device=cuda \
  wandb.project=${PROJECT_CAD}
