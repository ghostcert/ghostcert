#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --classifier_base transformer \
    --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
    --dataset imagenet \
    --image_folder images_100 \
    --starting_point 83 \
    --ending_point 100 \
    --sigma 0.25 2>&1 | tee log_densepure_0.25_imagenet_ours_remaining.txt &
pid1=$!
echo "Started command 1 (PID: $pid1)"

CUDA_VISIBLE_DEVICES=1 python -u main.py \
    --classifier_base transformer \
    --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
    --dataset imagenet \
    --image_folder images_100 \
    --starting_point 58 \
    --ending_point 100 \
    --sigma 0.50 2>&1 | tee log_densepure_0.50_imagenet_ours_remaining.txt &
pid2=$!
echo "Started command 2 (PID: $pid2)"

# CUDA_VISIBLE_DEVICES=1 python -u main.py \
#     --classifier_base transformer \
#     --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \
#     --dataset imagenet \
#     --image_folder images_100 \
#     --starting_point 0 \
#     --ending_point 100 \
#     --sigma 1.0 2>&1 | tee log_densepure_1.0_imagenet_ours.txt &
# pid1=$!
# echo "Started command 1 (PID: $pid1)"

wait $pid1 && echo "Command 1 densepure finished"
wait $pid2 && echo "Command 2 densepure finished"
# wait $pid3 && echo "Command 3 densepure finished"