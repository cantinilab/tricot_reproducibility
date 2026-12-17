#!/bin/bash
BENCHMARK_LAUNCHER_NAME="benchmarkMESTRO_Nt"
source benchmark_launchers/common.sh

### BoolODE Nt

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=HarissaModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=10 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=OTVeloModel \
  +model.params.method_type=Corr,Granger \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=CoExpressionModel \
  +model.params.method=pearson,spearman \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=9 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=CoExpressionModelTemporal \
  +model.params.method=pearson,spearman \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=9 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=GRNBoost2 \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=GRNBoost2Temporal \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=12 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=Genie3 \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=Genie3Temporal \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=12 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

# iOTModel: only keep non-default params here.
# BoolODE differs from defaults by epsilon0 and the euclidean reference plan.
python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=iOTModel \
  +model.params.epsilon0=0.25 \
  +model.params.reference_plan_type=euclidean \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=300 \
  hydra.launcher.mem_gb=10 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

# OTgrn keeps the larger memory, but walltime must stay within the 24h queue limit.
python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=${BOOLODE_DATASETS} \
  seed=${BOOLODE_SEEDS} \
  +Nt=${NT_GRID} \
  model.name=OTgrn \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BOOLODE_NT}

