#!/usr/bin/env bash

python main.py --classifier_base convolutional --model_path /data/ckpts/Smoothing_ResNet/models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar --output_path spoofing_results_resnet_dist2_10_sigma_025.csv
