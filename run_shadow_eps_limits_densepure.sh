#!/bin/bash

# Run command 1 with live terminal output + log file
CUDA_VISIBLE_DEVICES=1 python -u main_baseline_eps_limits.py \
  --classifier_base transformer \
  --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
  --dataset imagenet \
  --image_folder images_100 \
  --sigma 0.25 2>&1 | tee log_densepure_0.25_imagenet_shadow_eps_limits.txt &
pid1=$!
echo "Started command 1 (PID: $pid1)"

# # Run command 1 with live terminal output + log file
# CUDA_VISIBLE_DEVICES=1 python -u main_baseline_eps_limits.py \
#   --classifier_base transformer \
#   --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
#   --dataset imagenet \
#   --image_folder images_28_05_25 \
#   --sigma 0.5 2>&1 | tee log_densepure_0.50_imagenet_shadow_eps_limits.txt &
# pid1=$!
# echo "Started command 1 (PID: $pid1)"

# # Run command 1 with live terminal output + log file
# CUDA_VISIBLE_DEVICES=1 python -u main_baseline_eps_limits.py \
#   --classifier_base transformer \
#   --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
#   --dataset imagenet \
#   --image_folder images_28_05_25 \
#   --sigma 1.00 2>&1 | tee log_densepure_1.00_imagenet_shadow_eps_limits.txt &
# pid1=$!
# echo "Started command 1 (PID: $pid1)"

# Wait for both to finish
wait $pid1 && echo "Command 1 resnet finished"
# wait $pid2 && echo "Command 2 resnet finished"
# wait $pid3 && echo "Command 3 resnet finished"