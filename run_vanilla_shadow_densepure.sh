#!/bin/bash

# # Run command 1 with live terminal output + log file
# CUDA_VISIBLE_DEVICES=0 python -u main_baseline.py \
#   --classifier_base transformer \
#   --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
#   --dataset imagenet \
#   --image_folder images_100 \
#   --sigma 0.25 2>&1 | tee log_densepure_0.25_imagenet_vanilla_shadow.txt &
# pid1=$!
# echo "Started command 1 (PID: $pid1)"

# # Run command 3 with live terminal output + log file
# CUDA_VISIBLE_DEVICES=1 python -u main_baseline.py \
#   --classifier_base transformer \
#   --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
#   --dataset imagenet \
#   --image_folder images_100 \
#   --sigma 0.50 2>&1 | tee log_densepure_0.50_imagenet_vanilla_shadow.txt &
# pid2=$!
# echo "Started command 2 (PID: $pid2)"

# Run command 3 with live terminal output + log file
CUDA_VISIBLE_DEVICES=0 python -u main_baseline.py \
  --classifier_base transformer \
  --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
  --dataset imagenet \
  --image_folder images_100 \
  --sigma 1.0 2>&1 | tee log_densepure_1.0_imagenet_vanilla_shadow.txt &
pid3=$!
echo "Started command 3 (PID: $pid3)"

# Wait for both to finish
# wait $pid1 && echo "Command 1 resnet finished"
# wait $pid2 && echo "Command 2 resnet finished"
wait $pid3 && echo "Command 3 resnet finished"