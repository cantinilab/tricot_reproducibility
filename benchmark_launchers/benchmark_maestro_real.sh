#!/bin/bash

BENCHMARK_LAUNCHER_NAME="benchmarkMESTRO_real"
source benchmark_launchers/common.sh

### BCellDonor1

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=HarissaModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=10 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=HarissaRawModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=10 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=OTVeloModel \
  +model.params.method_type=Corr,Granger \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=CoExpressionModel \
  +model.params.method=pearson,spearman \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=9 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=CoExpressionModelTemporal \
  +model.params.method=pearson,spearman \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=9 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=GRNBoost2 \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=BCellDonor1 \
  model.name=GRNBoost2Temporal \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=12 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_BCELL1}

### Atherosclerosis (dataset key: CADstanford)

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=HarissaModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=10 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_CAD}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=HarissaRawModel \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=10 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_CAD}

# Memory increased to 20 GB because atherosclerosis OTVelo runs crashed before.
python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=OTVeloModel \
  +model.params.method_type=Corr,Granger \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=600 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_CAD}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=CoExpressionModel \
  +model.params.method=pearson,spearman \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=9 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_CAD}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=CoExpressionModelTemporal \
  +model.params.method=pearson,spearman \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=1 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=9 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_CAD}

# Needed more memory for CADStanford
python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=GRNBoost2 \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=ml4ig \
  device=cpu \
  wandb.project=${PROJECT_CAD}

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun dataset=CADstanford \
  model.name=GRNBoost2Temporal \
  experiment_seed=${EXP_SEEDS} \
  hydra.launcher.cpus_per_task=10 \
  hydra.launcher.timeout_min=1400 \
  hydra.launcher.mem_gb=20 \
  hydra.launcher.partition=common \
  device=cpu \
  wandb.project=${PROJECT_CAD}
