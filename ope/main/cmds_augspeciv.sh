#!/bin/bash

TASK="bsuite_cartpole"
# TASK="bsuite_mountain_car"
# TASK="bsuite_catch"
MAX_STEPS=10_000

# Final Run
NOISE=0.0
DEVICE=0
for i in {1..5}; do
    python run_augspeciv.py \
        --dataset_path="../" \
        --problem_config.task_name=$TASK \
        --problem_config.noise_level=$NOISE \
        --hpo=False \
        --max_steps=$MAX_STEPS \
        --device=$DEVICE
done
