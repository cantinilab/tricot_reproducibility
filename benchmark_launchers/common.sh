#!/bin/bash

# Shared benchmark launcher settings for Maestro and Jean Zay.
# Individual scenario scripts source this file to keep one place for:
# - timeout/interrupt behavior
# - common grids and seed lists
# - common W&B project naming

SUBMIT_GRACE_SECONDS=180
KILL_AFTER_SECONDS=30
SLEEP_BETWEEN_SUBMITS_SECONDS=20

BENCHMARK_LAUNCHER_NAME="${BENCHMARK_LAUNCHER_NAME:-benchmark}"

run_python_submit() {
  command timeout \
    --signal=INT \
    --kill-after="${KILL_AFTER_SECONDS}s" \
    "${SUBMIT_GRACE_SECONDS}s" \
    python -s "$@"
  status=$?

  if [ ${status} -eq 0 ]; then
    echo "[${BENCHMARK_LAUNCHER_NAME}] Submission command finished before timeout."
  elif [ ${status} -eq 124 ] || [ ${status} -eq 130 ] || [ ${status} -eq 137 ]; then
    echo "[${BENCHMARK_LAUNCHER_NAME}] Submission command interrupted after grace period; continuing to next block."
  else
    echo "[${BENCHMARK_LAUNCHER_NAME}] Submission command failed with exit code ${status}."
    return ${status}
  fi

  sleep "${SLEEP_BETWEEN_SUBMITS_SECONDS}"
}

python() {
  run_python_submit "$@"
}

EXP_SEEDS="8686,2222,2323,1212,5656"
BOOLODE_SEEDS="1,2,3,4,5,6,7,8,9,10"

BOOLODE_DATASETS="VSC,HSC,mCAD,GSD"
BOOLODE_50K_DATASETS="VSC50K,HSC50K,mCAD50K,GSD50K"

NT_GRID="3,5,10,15,20"
NC_GRID="500,2000,10000,25000,50000"
DROPOUT_GRID="0,50,70,90"

PROJECT_BOOLODE_NT="Benchmark_17May26_BoolODE_Nt"
PROJECT_BOOLODE_NC="Benchmark_17May26_BoolODE_Nc"
PROJECT_BOOLODE_DROPOUT="Benchmark_17May26_BoolODE_dropout"
PROJECT_BCELL1="Benchmark_9May26_BCellDonor1"
PROJECT_CAD="Benchmark_9May26_CADstanford"
