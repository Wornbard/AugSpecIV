#!/bin/bash

TASK="bsuite_cartpole"
# TASK="bsuite_mountain_car"
TASK="bsuite_catch"
MAX_STEPS=10_000

# Final Runs
DEVICE=5
for NOISE in 0.0 0.1 0.2 0.3 0.4 0.5; do
  echo "Running experiments with noise level: $NOISE"
  for i in {1..5}; do
    python run_speciv.py \
      --dataset_path="../" \
      --problem_config.task_name=$TASK \
      --problem_config.noise_level=$NOISE \
      --hpo=False \
      --max_steps=$MAX_STEPS \
      --device=$DEVICE
  done
done