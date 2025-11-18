#!/bin/bash

# # Set GPU ID to use
# export CUDA_VISIBLE_DEVICES=1

# # Run command 1 with live terminal output + log file
# CUDA_VISIBLE_DEVICES=0 python -u main_baseline_eps_limits.py \
#   --classifier_base ensemble \
#   --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-20.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-21.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-22.pth.tar \
#   --dataset imagenet \
#   --image_folder images_targeted_abstain \
#   --targeted y \
#   --obj_abstain y \
#   --sigma 0.25 2>&1 | tee log_ensemble_0.25_imagenet_shadow_eps_limits_abstain.txt &
# pid1=$!
# echo "Started command 1 (PID: $pid1)"

# # Run command 1 with live terminal output + log file
#  CUDA_VISIBLE_DEVICES=0 python -u main_baseline_eps_limits.py \
#   --classifier_base ensemble \
#   --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-10.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-11.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-12.pth.tar \
#   --dataset imagenet \
#   --image_folder images_targeted_abstain \
#   --targeted y \
#   --obj_abstain y \
#   --sigma 0.5 2>&1 | tee log_ensemble_0.50_imagenet_shadow_eps_limits_abstain.txt &
# pid2=$!
# echo "Started command 2 (PID: $pid2)"

# Run command 2 with live terminal output + log file
CUDA_VISIBLE_DEVICES=0 python -u main_baseline_eps_limits.py \
  --classifier_base ensemble \
  --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-0.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-1.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-2.pth.tar \
  --dataset imagenet \
  --image_folder images_targeted_abstain \
  --targeted y \
  --obj_abstain y \
  --sigma 1.00 2>&1 | tee log_ensemble_1.00_imagenet_shadow_eps_limits_abstain.txt &
pid3=$!
echo "Started command 3 (PID: $pid3)"

# # Wait for both to finish
# wait $pid1 && echo "Command 1 ensemble finished"
# wait $pid2 && echo "Command 2 ensemble finished"
wait $pid3 && echo "Command 3 ensemble finished"