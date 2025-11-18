#!/bin/bash
# (
#   for start in 0 20 40 60 80; do
#   # for start in 0; do
#     # Run command 1 with live terminal output + log file
#     finish=$((start + 20))
#     echo "start=$start, end=$finish"
#     CUDA_VISIBLE_DEVICES=0 python -u main.py \
#       --classifier_base convolutional \
#       --model_path models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar \
#       --dataset imagenet \
#       --image_folder images_targeted \
#       --starting_point "${start}" \
#       --ending_point "${finish}" \
#       --targeted y \
#       --sigma 0.25 2>&1 | tee log_resnet50_0.25_imagenet_ours_new_masking_targeted.txt &
#     pid1=$!
#     echo "Started command 1 (PID: $pid1)"
#     wait $pid1 && echo "Finished for 0.25"
#   done
# ) &

(
# for start in 0 20 40 60 80; do
for start in 0; do
  finish=$((start + 20))
  echo "start=$start, end=$finish"
  CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --classifier_base convolutional \
    --model_path models/imagenet/resnet50/noise_0.50/checkpoint.pth.tar \
    --dataset imagenet \
    --image_folder images_targeted_abstain \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --targeted y \
    --obj_abstain y \
    --sigma 0.5 2>&1 | tee log_resnet50_0.50_imagenet_ours_abstain.txt &
  pid2=$!
  echo "Started command 2 (PID: $pid2)"
  wait $pid2 && echo "Finished for 0.5"
done
) &

# (
# for start in 0 20 40 60 80; do
# # for start in 0; do
#   finish=$((start + 20))
#   echo "start=$start, end=$finish"
#   CUDA_VISIBLE_DEVICES=1 python -u main.py \
#     --classifier_base convolutional \
#     --model_path models/imagenet/resnet50/noise_1.00/checkpoint.pth.tar \
#     --dataset imagenet \
#     --image_folder images_targeted \
#     --starting_point "${start}" \
#     --ending_point "${finish}" \
#     --targeted y \
#     --sigma 1.0 2>&1 | tee log_resnet50_1.00_imagenet_ours_targeted.txt &
#   pid3=$!
#   echo "Started command 3 (PID: $pid3)"
#   wait $pid3 && echo "Finished for 1.0"
# done
# ) &

# Wait for all background loops to finish
wait
echo "All loops finished."