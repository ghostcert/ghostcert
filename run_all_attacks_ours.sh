#!/bin/bash

# run attack on resnet (0.25 on GPU 0 and 0.5 on GPU 1)
# Once this completes, run attack on resnet (1.00 on GPU 0) | Run attack on Ensemble (0.25 on GPU 1)
# Once this completes, run attack on Ensemble (0.5 on GPU 0 and 1.00 on GPU 1)

(
  for start in 0 20 40 60 80; do
    finish=$((start + 20))
    echo "start=$start, end=$finish"

    CUDA_VISIBLE_DEVICES=0 python -u main.py \
      --classifier_base convolutional \
      --model_path models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar \
      --dataset imagenet \
      --image_folder images_100_unmask \
      --starting_point "${start}" \
      --ending_point "${finish}" \
      --sigma 0.25 2>&1 | tee log_resnet50_0.25_imagenet_ours.txt &
    pid1=$!
    echo "Started command 1 (PID: $pid1)"
    wait $pid1 && echo "Finished for 0.25"
  done
) &

(
for start in 0 20 40 60 80; do
  finish=$((start + 20))
  echo "start=$start, end=$finish"
  CUDA_VISIBLE_DEVICES=1 python -u main.py \
    --classifier_base convolutional \
    --model_path models/imagenet/resnet50/noise_0.50/checkpoint.pth.tar \
    --dataset imagenet \
    --image_folder images_100_unmask \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --sigma 0.5 2>&1 | tee log_resnet50_0.50_imagenet_ours.txt &
  pid2=$!
  echo "Started command 2 (PID: $pid2)"
  wait $pid2 && echo "Finished for 0.5"
done
) &

# Wait for both loops to finish
wait

# Notify completion
echo "resnet (0.25 on GPU 0 and 0.5 on GPU 1) done!"

#--------------------------------------------------------------------------------
(
for start in 0 20 40 60 80; do
  finish=$((start + 20))
  CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --classifier_base convolutional \
    --model_path models/imagenet/resnet50/noise_1.00/checkpoint.pth.tar \
    --dataset imagenet \
    --image_folder images_100_unmask \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --sigma 1.00 2>&1 | tee log_resnet50_1.00_imagenet_ours.txt &
  pid3=$!
  echo "Started command 3 (PID: $pid3)"
  wait $pid3 && echo "Finished for 1.00"
done
) &

(
# Run command 1 with live terminal output + log file
for start in 0 10 20 30 40 50 60 70 80 90; do
  finish=$((start + 10))
  CUDA_VISIBLE_DEVICES=1 python -u main.py \
    --classifier_base ensemble \
    --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-20.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-21.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-22.pth.tar \
    --dataset imagenet \
    --image_folder images_100_unmask \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --sigma 0.25 2>&1 | tee log_ensemble_0.25_imagenet_ours.txt &
  pid4=$!
  echo "Started command 4 (PID: $pid4)"
  wait $pid4 && echo "Finished for 0.25"
done
) &

# Wait for both loops to finish
wait

# Notify completion
echo "resnet (1.00 on GPU 0) and ensemble (0.25 on GPU 1) done!"


#------------------------------------------------------------------------
(
# Run command 2 with live terminal output + log file
for start in 0 10 20 30 40 50 60 70 80 90; do
  finish=$((start + 10))
  CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --classifier_base ensemble \
    --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-10.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-11.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-12.pth.tar \
    --dataset imagenet \
    --image_folder images_100_unmask \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --sigma 0.5 2>&1 | tee log_ensemble_0.50_imagenet_ours.txt &
  pid5=$!
  echo "Started command 5 (PID: $pid5)"
  wait $pid5 && echo "Finished for 0.5"
done
) &

(
# Run command 3 with live terminal output + log file
for start in 0 10 20 30 40 50 60 70 80 90; do
  finish=$((start + 10))
  CUDA_VISIBLE_DEVICES=1 python -u main.py \
    --classifier_base ensemble \
    --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-0.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-1.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-2.pth.tar \
    --dataset imagenet \
    --image_folder images_100_unmask \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --sigma 1.00 2>&1 | tee log_ensemble_1.00_imagenet_ours.txt &
  pid6=$!
  echo "Started command 6 (PID: $pid6)"
  wait $pid6 && echo "Finished for 1.00"
done
) &

# Wait for both loops to finish
wait

# Notify completion
echo "Ensemble (0.5 on GPU 0 and 1.00 on GPU 1) done!"