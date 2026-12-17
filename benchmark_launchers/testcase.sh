#!/bin/bash

python run_benchmark_time_experiments.py --config-name=expe_configs_maestro --multirun \
  dataset=BCellDonor1Testcase,CADstanfordTestcase \
  model.name=iOTModel \
  +model.params.reference_plan_type=geodesic \
  +model.params.epsilon0=12 +model.params.epsilon1_auto=true \
  +model.params.gamma=0.5 +model.params.alpha=0.0 \
  +model.params.train_iters=10000 +model.params.lr=1e-4 \
  experiment_seed=8686 device=cuda save_interactions_csv=true \
  hydra.launcher.timeout_min=1400 hydra.launcher.cpus_per_task=1 \
  hydra.launcher.mem_gb=15 hydra.launcher.partition=gpu \
  hydra.launcher.gres=gpu:A100:1 \
  wandb.project=TestCases24Apr26
