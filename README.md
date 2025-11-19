# GhostCert (Our Attack)

+ We currently run our method on three different models, which are: Denoiser-BEiT, ResNet50, Ensemble-ResNet50
+ We also adapt Shadow attack to our code to run as well
+ We have an additional variant of the Shadow Attack, which is bound to perturbation limits similar to our attack
so that the L2-norm of the perturbation is always capped at epsilon.

**Code release** for [Certified but Fooled! Breaking Certified Defences with Ghost Certificates](https://arxiv.org/abs/2511.14003)

### Quick Start: Simplest way to run and test out our attack(s)


#### Convolutional model (ResNet50)

+ We can run the attack for ResNet50 using this script.
    ```
    python main.py --classifier_base convolutional --model_path /data/ckpts/Smoothing_ResNet/models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar --output_path spoofing_results_resnet_dist2_10_sigma_025.csv
    ```

#### Ensemble convolutional model (ResNet50-Ensemble)

+ We can run the attack ensemble resnet50 using this script

    ```
    python main.py --classifier_base ensemble --ensemble_weights models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-20.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-21.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-22.pth.tar --output_path spoofing_results_ensemble_rollout_dist2_10_sigma_025.csv
    ```

#### Transformer model with Denoiser (BEiT)

+ We can run the attack for beit using this script 
+ *NOTE*: It's recommended to use attention rollout so we don't have to manually choose a specific attention layer and also reduce noise

    ```
    python main.py --classifier_base transformer --model_path models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth \  --attn_type rollout  --output_path spoofing_results_densepure_rollout_dist2_10_sigma_025.csv

    ```
Notable flags:
+ targeted - y for a targeted (defaulted to n for untargeted)
+ sigma - (can either be 0.25, 0.50 or 1.0)

When the base classifier is "convolutional", model paths should be set according to the value of sigma used:
+ sigma = 0.25
```
models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar
```
+ sigma = 0.50
```
models/imagenet/resnet50/noise_0.50/checkpoint.pth.tar
```
+ sigma = 1.0
```
models/imagenet/resnet50/noise_1.00/checkpoint.pth.tar
```

Similarly, when the base classifier is "ensemble", model paths should also be set according the value of sigma used:
+ sigma = 0.25
```
models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-20.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-21.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-025/checkpoint-22.pth.tar
```
+ sigma = 0.50
```
models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-10.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-11.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-050/checkpoint-12.pth.tar
```
+ sigma = 1.0
```
models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-0.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-1.pth.tar models/smoothing-ensemble-models/models-imagenet/consistency-resnet50-100/checkpoint-2.pth.tar
```

When the base classifier is "transformer", the model path will always be:
```
models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth
```
This is because denoising smoothing does not rely on base classifiers being pretrained on noise.

#### Generating image IDs which are correctly classified by the smoothed model

+ Run the script get_desired_images_resnet.sh to get image IDs of 100 correctly classified observations by ResNet-50 under Randomized Smoothing at each sigma (0.25, 0.50 and 1.0).
+ Run the script get_desired_images_ensemble.sh to get image IDs of 100 correctly classified observations by the ensemble of 3 consistency-trained ResNet-50 models under Randomized Smoothing at each sigma (0.25, 0.50 and 1.0).
+ Run the script get_desired_images_densepure.sh to get image IDs of 100 correctly classified observations by DensePure (denoiser + transformer) at each sigma (0.25, 0.50 and 1.0).

Running each of the scripts above generates a CSV for each sigma. These CSVs are present in the folder **desired_image_info_for_exp**. All of these scripts run the Python script named generate_desired_image_ids.py .

#### Generating all original images (before being subjected to any adversarial attack)

Run the Python script generate_original_images.py to generate original images for all model - sigma combinations. The images are generated in the **images_original** folder.

#### Running the algorithms
+ To run our attack, run either run_our_attack_resnet.sh, run_our_attack_ensemble.sh or run_our_attack_densepure.sh (please note the parameters). The attacks can be targeted/untargeted or targeted-abstain. Please note GPU workloads while running the attacks. Each .sh file contains 3 different scripts to run 3 different attacks (diff sigma level). You may need to comment out some so that the GPU workload is managed well. Not that for our attack, due to memory leaks in the GradCAM module, single and ensemble attacks are run in loops for batches of 20 images for single and batches of 10 images for Ensemble.
+ To run shadow attack, run either run_vanilla_shadow_resnet.sh, run_vanilla_shadow_ensemble.sh or run_vanilla_shadow_densepure.sh (please note the parameters). The attacks can be targeted/untargeted or targeted-abstain. Each .sh file contains 3 different scripts to run 3 different attacks (diff sigma level). You may need to comment out some so that the GPU workload is managed well.
+ To run bounded shadow attack, run either run_shadow_eps_limits_resnet.sh, run_shadow_eps_limits_ensemble.sh or run_shadow_eps_limits_densepure.sh (please note the parameters). The attacks can be targeted/untargeted or targeted-abstain. Each .sh file contains 3 different scripts to run 3 different attacks (diff sigma level). You may need to comment some so that the GPU workload is managed well. Some of the .sh files may have code blocks that were used to run the attack at a particular setting and may not always correspond to sigma values.

#### Some notable References:
1. [Randomized smoothing](https://github.com/locuslab/smoothing)
2. [Smoothing ensembles](https://github.com/eth-sri/smoothing-ensembles)
3. [DensePure](https://github.com/Jayfeather1024/DensePure)
4. [SAM](https://github.com/facebookresearch/segment-anything)
5. [Baseline-ShadowAttack](https://github.com/AminJun/BreakingCertifiableDefenses)
