#!/bin/bash

TASK="bsuite_cartpole"
# TASK="bsuite_mountain_car"
# TASK="bsuite_catch"
DEVICE=1
# NOISE=0.0
HPO=True
LEARNER="LearnerFuncBO"
MAX_STEPS=10_000

# for NOISE in 0.0 0.1 0.2 0.3 0.4 0.5; do
#   echo "Running experiments with noise level: $NOISE"
#   for i in {1..5}; do
#     python run_dfiv.py \
#       --dataset_path="../" \
#       --problem_config.task_name=$TASK \
#       --problem_config.noise_level=$NOISE \
#       --learner=$LEARNER \
#       --max_steps=$MAX_STEPS \
#       --device=$DEVICE
#   done
# done

python run_dfiv.py \
  --dataset_path="../" \
  --problem_config.task_name=$TASK \
  --hpo=$HPO \
  --learner=$LEARNER \
  --max_steps=$MAX_STEPS \
  --device=$DEVICE