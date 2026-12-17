#!/bin/bash

# Run from reproducibility_code/ on Jean Zay for S16-S19.
BENCHMARK_LAUNCHER_NAME="TRICOT_sensitivity_JZ"
source benchmark_launchers/common.sh
SUBMIT_GRACE_SECONDS=600

study="${1:-all}"
case "$study" in
  grid|epsilon0|epsilon1|effective_ridge|zero_init|all) ;;
  *) echo "Choose grid, epsilon0, epsilon1, effective_ridge, zero_init or all" >&2; exit 2 ;;
esac

submit_sensitivity() {
  local project="$1"
  shift  # Forward only the Hydra overrides in "$@".
  python run_benchmark_time_experiments.py --config-name=expe_configs_jz --multirun \
    dataset=BCellDonor1,CADstanford model.name=iOTModel \
    experiment_seed=8686,2222,2323 device=cuda \
    hydra.launcher.cpus_per_task=3 hydra.launcher.timeout_min=600 \
    wandb.project="$project" "$@"
}

# S16-S17 vary the two entropies together. The full design contains 648 jobs.
if [[ "$study" == all || "$study" == grid ]]; then
  submit_sensitivity TRICOT_hyperparam_sensitivity \
    +model.params.reference_plan_type=geodesic,geodesic_full,euclidean \
    +model.params.epsilon0=0.1,1,3,6,12,24 +model.params.epsilon1_auto=true \
    +model.params.gamma=0.1,0.25,0.5,1,2,6
fi

# S18 separates the two entropies. Explicit epsilon1 needs automatic off.
submit_entropy() {
  submit_sensitivity TRICOT_eps0eps1_sensitivity \
    +model.params.reference_plan_type=geodesic +model.params.epsilon1_auto=false \
    +sensitivity_axis="$1" +model.params.epsilon0="$2" \
    +model.params.epsilon1="$3" +model.params.gamma="$4"
}

if [[ "$study" == all || "$study" == epsilon0 ]]; then
  submit_entropy epsilon0 0.1,1,6,12 12 0.5
fi
if [[ "$study" == all || "$study" == epsilon1 ]]; then
  # Pair epsilon1 and gamma so their product stays at 6.
  submit_entropy epsilon1 12 0.1 60
  submit_entropy epsilon1 12 1 6
  submit_entropy epsilon1 12 6 1
  submit_entropy epsilon1 12 12 0.5
fi
if [[ "$study" == all || "$study" == effective_ridge ]]; then
  submit_entropy effective_ridge 12 12 0.1,0.25,0.5,1,2,6
fi

# S19 includes both references with the same zero initialization.
if [[ "$study" == all || "$study" == zero_init ]]; then
  submit_sensitivity TRICOT_uniform_zero_init_controls \
    +control=zero_init +model.params.zero_init=true \
    +model.params.reference_plan_type=geodesic,diffuse \
    +model.params.epsilon0=12 +model.params.epsilon1=12 \
    +model.params.epsilon1_auto=false +model.params.gamma=0.5
fi
