#!/bin/bash

# (
# # Run command 1 with live terminal output + log file
# for start in 0 10 20 30 40 50 60 70 80 90; do
#   finish=$((start + 10))
#   CUDA_VISIBLE_DEVICES=0 python -u main.py \
#     --classifier_base ensemble \
#     --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-20.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-21.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-22.pth.tar \
#     --dataset imagenet \
#     --image_folder images_targeted_abstain \
#     --starting_point "${start}" \
#     --ending_point "${finish}" \
#     --targeted y \
#     --obj_abstain y \
#     --sigma 0.25 2>&1 | tee log_ensemble_0.25_imagenet_ours_new_masking_abstain.txt &
#   pid1=$!
#   echo "Started command 1 (PID: $pid1)"
#   wait $pid1 && echo "Finished!"
# done
# ) &

(
# Run command 2 with live terminal output + log file
# for start in 0 10 20 30 40 50 60 70 80 90; do
for start in 0 10; do
  finish=$((start + 10))
  CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --classifier_base ensemble \
    --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-10.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-11.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-12.pth.tar \
    --dataset imagenet \
    --image_folder images_ablation_11_11_25 \
    --starting_point "${start}" \
    --ending_point "${finish}" \
    --top_k 3 \
    --targeted y \
    --sigma 0.5 2>&1 | tee log_ensemble_0.50_imagenet_ours_ablation_k.txt &
  pid2=$!
  echo "Started command 2 (PID: $pid2)"
  wait $pid2 && echo "Finished!"
done
) &

# (
# # Run command 3 with live terminal output + log file
# for start in 0 10 20 30 40 50 60 70 80 90; do
#   finish=$((start + 10))
#   CUDA_VISIBLE_DEVICES=0 python -u main.py \
#     --classifier_base ensemble \
#     --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-0.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-1.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-2.pth.tar \
#     --dataset imagenet \
#     --image_folder images_targeted_abstain \
#     --starting_point "${start}" \
#     --ending_point "${finish}" \
#     --targeted y \
#     --obj_abstain y \
#     --sigma 1.00 2>&1 | tee log_ensemble_1.00_imagenet_ours_new_masking_abstain.txt &
#   pid3=$!
#   echo "Started command 3 (PID: $pid3)"
#   wait $pid3 && echo "Finished!"
# done
# ) &

# Wait for all background loops to finish
wait
echo "All loops finished."