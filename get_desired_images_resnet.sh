#!/bin/bash

# Set GPU ID to use
export CUDA_VISIBLE_DEVICES=0

# Run command 1 with live terminal output + log file
python -u generate_desired_image_ids.py \
  --classifier_base convolutional \
  --model_path models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar \
  --dataset imagenet \
  --start_image_index 221 \
  --sigma 0.25 2>&1 | tee out_resnet50_0.25_imagenet.txt &
pid1=$!
echo "Started command 1 (PID: $pid1)"

# Run command 1 with live terminal output + log file
python -u generate_desired_image_ids.py \
  --classifier_base convolutional \
  --model_path models/imagenet/resnet50/noise_0.50/checkpoint.pth.tar \
  --dataset imagenet \
  --start_image_index 221 \
  --sigma 0.5 2>&1 | tee out_resnet50_0.50_imagenet.txt &
pid2=$!
echo "Started command 2 (PID: $pid2)"

# Run command 2 with live terminal output + log file
python -u generate_desired_image_ids.py \
  --classifier_base convolutional \
  --model_path models/imagenet/resnet50/noise_1.00/checkpoint.pth.tar \
  --dataset imagenet \
  --start_image_index 221 \
  --sigma 1.00 2>&1 | tee out_resnet50_1.00_imagenet.txt &
pid3=$!
echo "Started command 3 (PID: $pid3)"

# Wait for both to finish
wait $pid1 && echo "Command 1 finished"
wait $pid2 && echo "Command 2 finished"
wait $pid3 && echo "Command 3 finished"