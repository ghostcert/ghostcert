#!/bin/bash

# Set GPU ID to use
export CUDA_VISIBLE_DEVICES=0

# Run command 1 with live terminal output + log file
CUDA_VISIBLE_DEVICES=0 python -u generate_desired_image_ids.py \
  --classifier_base transformer \
  --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
  --attn_type rollout \
  --dataset imagenet \
  --start_image_index 221 \
  --sigma 0.25 2>&1 | tee desired_image_info_for_exp/logging/out_densepure_0.25_imagenet.txt &
pid1=$!
echo "Started command 1 (PID: $pid1)"

# Run command 1 with live terminal output + log file
CUDA_VISIBLE_DEVICES=1 python -u generate_desired_image_ids.py \
  --classifier_base transformer \
  --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
  --attn_type rollout \
  --dataset imagenet \
  --start_image_index 221 \
  --sigma 0.5 2>&1 | tee desired_image_info_for_exp/logging/out_densepure_0.50_imagenet.txt &
pid2=$!
echo "Started command 2 (PID: $pid2)"

# Run command 2 with live terminal output + log file
CUDA_VISIBLE_DEVICES=1 python -u generate_desired_image_ids.py \
  --classifier_base transformer \
  --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
  --attn_type rollout \
  --dataset imagenet \
  --start_image_index 221 \
  --sigma 1.00 2>&1 | tee desired_image_info_for_exp/logging/out_densepure_1.00_imagenet.txt &
pid3=$!
echo "Started command 3 (PID: $pid3)"

# Wait for both to finish
wait $pid1 && echo "Command 1 finished"
wait $pid2 && echo "Command 2 finished"
wait $pid3 && echo "Command 3 finished"