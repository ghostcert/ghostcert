#!/bin/bash

# Set GPU ID to use
# export CUDA_VISIBLE_DEVICES=0

# Run command 1 with live terminal output + log file
CUDA_VISIBLE_DEVICES=0 python -u main_baseline_eps_limits.py \
  --classifier_base convolutional \
  --model_path models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar \
  --dataset imagenet \
  --image_folder images_targeted_abstain \
  --targeted y \
  --obj_abstain y \
  --sigma 0.25 2>&1 | tee log_resnet50_0.25_imagenet_shadow_eps_limits_abstain.txt &
pid1=$!
echo "Started command 1 (PID: $pid1)"


# Run command 1 with live terminal output + log file
CUDA_VISIBLE_DEVICES=0 python -u main_baseline_eps_limits.py \
  --classifier_base convolutional \
  --model_path models/imagenet/resnet50/noise_0.50/checkpoint.pth.tar \
  --dataset imagenet \
  --image_folder images_targeted_abstain \
  --targeted y \
  --obj_abstain y \
  --sigma 0.5 2>&1 | tee log_resnet50_0.50_imagenet_shadow_eps_limits_abstain.txt &
pid2=$!
echo "Started command 2 (PID: $pid2)"

# Run command 2 with live terminal output + log file
CUDA_VISIBLE_DEVICES=0 python -u main_baseline_eps_limits.py \
  --classifier_base convolutional \
  --model_path models/imagenet/resnet50/noise_1.00/checkpoint.pth.tar \
  --dataset imagenet \
  --image_folder images_targeted_abstain \
  --targeted y \
  --obj_abstain y \
  --sigma 1.0 2>&1 | tee log_resnet50_1.00_imagenet_shadow_eps_limits_abstain.txt &
pid3=$!
echo "Started command 3 (PID: $pid3)"

# Wait for both to finish
wait $pid1 && echo "Command 1 resnet finished"
wait $pid2 && echo "Command 2 resnet finished"
wait $pid3 && echo "Command 3 resnet finished"