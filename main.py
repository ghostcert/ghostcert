import os
import torch
import torch.nn.functional as F
import heapq
import numpy as np
import csv
import pandas as pd
import random

from utils import *
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from timm.models.layers import PatchEmbed
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names
from attention import extract_attention, create_attn_mask
from spoofing_attack import spoofing_attack
from shadow_attack import SmoothAttack
from smoothing_ensembles.smooth_ensemble import Ensemble

import sys
import gc
import tracemalloc

# for densepure defense
sys.path.append("./DensePure")

# for baselinse (original) certified random smoothing defense
# sys.path.insert(0, './smoothing/code')

from core import Smooth


def get_parser():
    parser = argparse.ArgumentParser(description=globals()["__doc__"])

    # diffusion models
    # parser.add_argument('--config', type=str, required=True, help='Path to the config file')
    # parser.add_argument('--config', type=str, default='/home/viet/Documents/GitHub/DensePure/run_scripts/imagenet.yml', required=True, help='Path to the config file')

    # use correct SAM_path when running in different machines
    parser.add_argument(
        "--SAM_path",
        type=str,
        default="/models/sam/sam_vit_h_4b8939.pth",
        help="Path to the SAM model",
    )
    parser.add_argument(
        "--minimum_area", type=int, default=300, help="minimum area for mask"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="spoofing_results.csv",
        help="Path to store results",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar",
        help="Path to store results",
    )
    parser.add_argument(
        "--classifier_base",
        type=str,
        default="convolutional",
        help="transfomer or convolutional",
    )
    parser.add_argument(
        "--ensemble_weights",
        type=str,
        help="path to saved pytorch models of base classifiers",
        nargs="+",
    )
    parser.add_argument(
        "--aggregration_scheme",
        type=int,
        default=0,
        help="0 is default softvoting; 1 is hard voting; 2 is softvoting after softmax, 3 and 4 are weightings according to prelearned weights for specific models",
    )
    parser.add_argument(
        "--attn_type", type=str, default="rollout", help="rollout or normal"
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=1000,
        help="number of classes in the classifier",
    )

    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--exp", type=str, default="exp", help="Path for saving running related data."
    )
    parser.add_argument(
        "--verbose",
        type=str,
        default="info",
        help="Verbose level: info | debug | warning | critical",
    )
    parser.add_argument(
        "-i",
        "--image_folder",
        type=str,
        default="images",
        help="The folder name of samples",
    )
    parser.add_argument(
        "--diffusion_type", type=str, default="guided_ddpm", help="[ddpm, sde]"
    )
    parser.add_argument(
        "--score_type",
        type=str,
        default="guided_diffusion",
        help="[guided_diffusion, score_sde]",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="imagenet",
        help="which domain: celebahq, cat, car, imagenet",
    )
    parser.add_argument(
        "--classifier_name",
        type=str,
        default="Eyeglasses",
        help="which classifier to use",
    )
    parser.add_argument("--partition", type=str, default="val")
    parser.add_argument("--lp_norm", type=str, default="L2", choices=["Linf", "L2"])

    # certified robustness
    parser.add_argument(
        "--sigma", type=float, default=0.25, help="noise hyperparameter"
    )
    parser.add_argument(
        "--classifier_sigma",
        type=str,
        default=0.00,
        help="sigma for choosing classifier",
    )
    parser.add_argument(
        "--skip", type=int, default=100, help="how many examples to skip"
    )
    parser.add_argument(
        "--max", type=int, default=-1, help="stop after this many examples"
    )
    parser.add_argument("--N0", type=int, default=100)
    parser.add_argument("--N", type=int, default=10000, help="number of samples to use")
    parser.add_argument(
        "--alpha", type=float, default=0.001, help="failure probability"
    )
    parser.add_argument("--certified_batch", type=int, default=16, help="batch size")
    parser.add_argument(
        "--outfile", type=str, default="results/test5000", help="output file"
    )

    # parser.add_argument('--use_id', action='store_true', help='evaluate specific sample')
    parser.add_argument(
        "--use_id", action="store_false", help="evaluate specific sample"
    )

    parser.add_argument(
        "--sample_id", type=int, nargs="+", default=[0], help="sample id for evaluation"
    )
    parser.add_argument(
        "--certify_mode", type=str, default="purify", help="base, purify or both"
    )
    parser.add_argument("--advanced_classifier", type=str, default="beit", help="vit")
    parser.add_argument("--vit_batch", type=int, default=0, help="batch size")
    parser.add_argument(
        "--use_one_step", action="store_true", help="whether to use one step denoise"
    )
    parser.add_argument(
        "--use_parallel",
        action="store_true",
        help="whether to use multi gpus to compute radius",
    )
    parser.add_argument(
        "--save_predictions", action="store_true", help="whether to save predictions"
    )
    parser.add_argument(
        "--predictions_path", type=str, default="../npy", help="npy save file"
    )
    parser.add_argument("--reverse_seed", type=int, default=3, help="reverse seed")

    # parser.add_argument('--use_t_steps', action='store_true', help='whether to use t steps denoise')
    parser.add_argument(
        "--use_t_steps", action="store_false", help="whether to use t steps denoise"
    )

    parser.add_argument(
        "--num_t_steps", type=int, default=2, help="numbers of reverse t steps"
    )
    parser.add_argument("--t_plus", type=int, default=0, help="perturbation of t")
    parser.add_argument(
        "--t_total", type=int, default=4000, help="total t to reduce reverse t"
    )
    parser.add_argument(
        "--save_info", action="store_true", help="whether to save image logits"
    )

    # beta version param
    parser.add_argument(
        "--use_clustering",
        action="store_true",
        help="whether to use clustering when purifying",
    )
    parser.add_argument("--clustering_batch", type=int, default=100)
    parser.add_argument(
        "--clustering_method", type=str, default="none", help="classifier"
    )

    # Add additional arguments
    parser.add_argument('--dataset', type=str,
                        default='imagenet', help="choose dataset") # specifies dataset
    parser.add_argument('--starting_point', type=int,
                        default=0, help="choose starting index of image") # specifies starting index
    parser.add_argument('--ending_point', type=int,
                        default=20, help="choose ending index of image") # specifies ending index
    parser.add_argument('--targeted', type=str,
                        default='n', help="decide is attack is targeted/untargeted") # y for targeted attack, n otherwise
    parser.add_argument('--obj_abstain', type=str,
                        default="n", help="decide if objective is spoofing or to abstain") # y for an experimental abstain objective, n otherwise
    parser.add_argument('--ablation_mask_no_sam', type=str,
                        default='n', help="mask is random if the flag is set to y (used for ablation studies).")
    parser.add_argument('--ablation_mask_sam', type=str,
                        default='n', help="mask is random if the flag is set to y (used for ablation studies). SAM included.")
    # Add additional arguments
    parser.add_argument('--top_k', type=int,
                        default=5, help="Number of SAM masks to keep") # Specifies number of SAM mask to keep after saliency analysis

    return parser

def print_memory(tag=""):
    '''
    Function to display memory usage.
    '''
    print(f"[{tag}] Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB | Reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

def main(args):

    # ============================================
    # 0. Printing Config
    # ============================================

    print("MODEL: ", args.classifier_base)
    print("SIGMA: ", args.sigma)
    print("Dataset: ", args.domain)

    # ============================================
    # 1. Load data
    # ============================================
    dataset = args.dataset
    sigma = args.sigma # load sigma from args
    batch_size = 1
    
    # Choose image IDs (100 images for now)
    image_info = pd.read_csv( # File containing image IDs of correctly classified images.
        f"desired_image_info_for_exp/desired_images_info_{args.classifier_base}_{sigma}_{dataset}.csv")
    id_list_univ = image_info["indices"].to_list().copy()
    id_list_univ = [int(each) for each in id_list_univ]

    if len(id_list_univ) > (args.ending_point - args.starting_point):
        id_list_univ = id_list_univ[args.starting_point:args.ending_point].copy()

    testloader, testset = load_data(dataset, batch_size=batch_size,
                                    sample_indices=id_list_univ)

    print("NUM CANDIDATES: ", len(id_list_univ))

    # ============================================
    # 2. Load Arguments for smoothed_classifier
    # ============================================
    config = make_config(args)
    log_dir = os.path.join(args.image_folder, "seed" + str(args.seed))
    os.makedirs(log_dir, exist_ok=True)
    args.log_dir = log_dir

    # ============================================
    # 3. Load model and create smoothed_classifier
    # ============================================
    base_classifier2 = load_model(
        args.classifier_base, args.domain, args, config, args.model_path
    )
    smoothed_classifier = load_smooth_model(
        base_classifier2,
        args.classifier_base,
        args,
        config,
        args.num_classes,
        sigma,
        args.aggregration_scheme,
    )

    # ============================================
    # 4. Load SAM
    # ============================================
    # sam_checkpoint = args.SAM_path #"/home/harry/spoofing_certify_attack/sam_ckpt/sam_vit_h_4b8939.pth"
    sam_checkpoint = "models/sam/sam_vit_h_4b8939.pth"  # "/home/harry/spoofing_certify_attack/sam_ckpt/sam_vit_h_4b8939.pth"
    model_type = "vit_h"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.eval().cuda()
    mask_generator = SamAutomaticMaskGenerator(
        sam, pred_iou_thresh=0.95, box_nms_thresh=0.8
    )

    # ============================================
    # 5. Attack setup (configure)
    # ============================================
    distortions = [2, 4, 6, 8, 10]
    N_total = 0
    avg_radii_all = [0 for _ in distortions]

    # Counter to use to calculate avg radii (excluding all abstains)
    radii_no_abstain_counts = [0 for _ in distortions]

    avg_radii_no_abstain = [0 for _ in distortions]
    avg_radii_spoofed = [0 for _ in distortions]
    ASRs = [0 for _ in distortions]
    ASR_abstains = [0 for _ in distortions]
    ASR_no_abstains = [0 for _ in distortions]

    lamda = 4e-1
    num_iter = 80
    batchsize = 100
    target = False if args.targeted == 'n' else True

    N0 = 10  # 0
    N = 1000  # 0
    alpha = 0.001
    batch = 20
    clustering_method = None
    idx = None
    results = []
    # k = 5
    k = int(args.top_k) # Number of top masks to keep

    if args.classifier_base == "transformer":
        # train_nodes, eval_nodes = get_graph_node_names(base_classifier2.classifier)
        # print(eval_nodes)
        feature_extractor = create_feature_extractor(
            base_classifier2.classifier,
            return_nodes=[f"blocks.{i}.attn.softmax" for i in range(24)],
            tracer_kwargs={"leaf_modules": [PatchEmbed]},
        )

    if args.classifier_base == "dmae":
        return_nodes = [f"blocks.{i}.attn" for i in range(12)]
        feature_extractor = ViTFeatureExtractor(base_classifier2, return_nodes)

    # ============================================
    # 6. Attack Eval
    # ============================================
    # Loop over eval-set

    for img_index in range(len(id_list_univ)):
        N_total += 1

        # Loop over distortion levels
        for d, distortion in enumerate(distortions):
            print(f"********* ID: {id_list_univ[img_index]}  ---  Distortion: {distortion} **********")
            # a. Load input
            print(f"The image index is {img_index}")
            oimg, olabel = testset[img_index]
            # H,W = oimg.shape[1],oimg.shape[2]
            oimg = torch.unsqueeze(oimg, 0).cuda()

            # b. Reload model each iteration due to deleting model after attack for memory saving
            base_classifier = load_model(
                args.classifier_base, args.domain, args, config, args.model_path
            )

            if args.classifier_base == "ensemble":
                base_classifier = Ensemble(base_classifier)

            if args.ablation_mask_no_sam == "y":
                # Generate a random binary mask (values 0 or 1)
                mask_one_channel = torch.randint(0, 2, (1, 1, 224, 224))  # shape: (batch, channel, height, width)

                # Duplicate across 3 channels
                mask = mask_one_channel.repeat(1, 3, 1, 1)  # shape: (1, 3, 224, 224)
                mask = mask.float().cuda()
            else:

                # c1. Mask generation
                masks = mask_generator.generate(
                    (oimg[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                )

                # Update K based on whether k > number of available masks
                k = int(args.top_k) if int(args.top_k) <= len(masks) else len(masks)

                if args.ablation_mask_sam == "y":
                    rand_indices = random.sample(range(len(masks)), k)
                    random_masks = [masks[i] for i in rand_indices]

                    # Combine all top-k masks into one
                    random_masks = [torch.stack(
                        [
                            torch.tensor(m["segmentation"], dtype=torch.float)
                            for _ in range(3)
                        ],
                        dim=0,
                    ).cuda() for m in random_masks]
                    # combined_mask = torch.zeros_like(random_masks[0][2])
                    combined_mask = torch.zeros_like(oimg[0])
                    for mask in random_masks:
                        combined_mask += mask
                    mask = combined_mask.unsqueeze(0).cuda()
                else:
                    print(f"k = {k}")

                    # c2. Filter out small masks
                    filtered_masks = []
                    all_sam_mask = torch.zeros_like(oimg[0])
                    for i, m in enumerate(masks):
                        if m["area"] >= args.minimum_area:
                            filtered_masks.append(m)

                    del masks
                    torch.cuda.empty_cache()

                    # c3. Generate unmask that covers all areas have not been assigned to any mask
                    for i, m in enumerate(filtered_masks):
                        mask_i = (
                            torch.stack(
                                [
                                    torch.tensor(m["segmentation"], dtype=torch.float)
                                    for _ in range(3)
                                ],
                                dim=0,
                            )
                            .cuda()
                            .unsqueeze(0)
                        )
                        all_sam_mask += torch.stack(
                            [
                                torch.tensor(m["segmentation"], dtype=torch.float)
                                for _ in range(3)
                            ],
                            dim=0,
                        ).cuda()

                    unmask = 1 - torch.clamp(all_sam_mask, 0, 1).detach().cpu()

                    del all_sam_mask, mask_i
                    torch.cuda.empty_cache()

                    # d. Generate salient region using Attention or GradCAM
                    if args.classifier_base == "transformer":
                        salient_map = attention_map(
                            base_classifier.classifier, feature_extractor, oimg, args.attn_type
                        )
                    elif args.classifier_base == "dmae":
                        salient_map = attention_map_dmae(
                            base_classifier, feature_extractor, oimg, args.attn_type
                        )
                    elif args.classifier_base == "convolutional":
                        salient_map = grad_cam(base_classifier, oimg)
                    else:
                        salient_map = grad_cam_ensemble(base_classifier, oimg)

                    # ------------------------  ------------------------
                    # e. Create SAM+ATTN/GradCAM mask: mask selection score and select the best mask
                    top_k_masks = []

                    # a scalar mask identifier used as a tiebreaker between masks with same score
                    mask_id = 0

                    for i, m in enumerate(filtered_masks):
                        overlap_mask = m["segmentation"] * salient_map  # avg_attn_mask
                        score = overlap_mask.sum() / (
                            m["segmentation"].sum() + salient_map.sum()
                        )  # avg_attn_mask.sum())
                        mask_i = (
                            torch.stack(
                                [
                                    torch.tensor(m["segmentation"], dtype=torch.float)
                                    for _ in range(3)
                                ],
                                dim=0,
                            )
                            .cuda()
                            .unsqueeze(0)
                        )

                        # Use a heap to maintain the top-k masks
                        if len(top_k_masks) < k:
                            try:
                                heapq.heappush(top_k_masks, (score, mask_id, mask_i))
                            except:
                                print("Error")
                                print(score)
                                print(mask_i)
                        else:
                            heapq.heappushpop(top_k_masks, (score, mask_id, mask_i))
                        mask_id += 1

                    overlap_mask = unmask * salient_map  # avg_attn_mask
                    score = overlap_mask.sum() / (
                        unmask.sum() + salient_map.sum()
                    )  # avg_attn_mask.sum())

                    unmask = unmask.cuda().unsqueeze(0)
                    if len(top_k_masks) < k:
                        print(score)
                        print(mask_i)
                        heapq.heappush(top_k_masks, (score, mask_id, unmask))
                    else:
                        heapq.heappushpop(top_k_masks, (score, mask_id, unmask))

                    del unmask, salient_map
                    torch.cuda.empty_cache()

                    # Combine all top-k masks into one
                    combined_mask = torch.zeros_like(top_k_masks[0][2])
                    for score, mask_id, mask in top_k_masks:
                        combined_mask += mask

                    # change value > 1 to 1
                    combined_mask = torch.clamp(combined_mask, 0, 1)

                    del top_k_masks
                    torch.cuda.empty_cache()
                    mask = combined_mask.cuda()

            epsilon = distortion  # L2 distance

            # Directory for saving images for comparison
            save_dir = os.path.join(
                args.image_folder,
                f"ours_{args.classifier_base}_sigma{sigma}_dist{distortion}_seed{args.seed}",
            )
            
            # Save mask for visualization
            imsave(mask, save_dir, is_mask=True, i=id_list_univ[img_index])
            # ====================================================================================================
            # ======================  Spoofing_attack = generate spoofing certificate  ===========================
            # ====================================================================================================

            # ===== 1. attack =====
            y = None
            target_label = None
            if target:
                start = img_index
                while True:
                    _, target_label = testset[start]
                    if target_label != olabel:
                        y = torch.tensor([target_label]).cuda()
                        break
                    start = (start + 1) % len(id_list_univ)
            else:
                y = torch.tensor([olabel]).cuda()

            # Perform targeted / untargeted attack
            attack = spoofing_attack()

            # Decide if objective is to spoof or to obtain abstain (targeted only)
            if args.obj_abstain == "n": # Objective: Spoof
                perturbation = attack.attack_mult_iter_mini_batch(
                    # args.classifier_base,
                    base_classifier,
                    oimg,
                    y,
                    target,
                    epsilon,
                    lamda,
                    num_iter,
                    batchsize,
                    args.sigma,
                    mask,
                )
            else: # Objective: abstain (experimental: not used)
                perturbation = attack.attack_mult_iter_mini_batch_abstain(
                    # args.classifier_base,
                    base_classifier,
                    oimg,
                    y,
                    epsilon,
                    lamda,
                    num_iter,
                    batchsize,
                    args.sigma,
                    mask,
                )

            del mask, y, attack
            torch.cuda.empty_cache()

            # ===== 2. Certify =====
            with torch.no_grad():
                if args.classifier_base == "transformer":
                    prediction, radius, n0_predictions, n_predictions = (
                        smoothed_classifier.certify(
                            torch.clamp(perturbation + oimg, 0, 1),
                            N0,
                            N,
                            idx,
                            alpha,
                            batch,
                            clustering_method,
                        )
                    )
                else:
                    prediction, radius = smoothed_classifier.certify(
                        torch.clamp(perturbation + oimg, 0, 1), N0, N, alpha, batch
                    )
            
            if target:
                print(
                    "prediction={}, target={}, ground truth={}, radius={}".format(
                        prediction, target_label, olabel, radius
                    )
                )
            else:
                print(
                    "prediction={}, ground truth={}, radius={}".format(
                        prediction, olabel, radius
                    )
                )

            torch.cuda.empty_cache()

            # Update ASR per distortion level (includes abstains)
            if target:
                if prediction == target_label:
                    ASRs[d] += 1

                    # Update avg certification radius (only for spoofed observations | targeted)
                    avg_radii_spoofed[d] += radius
            else:
                if prediction != olabel:
                    ASRs[d] += 1
            
            # Update ASR no abstains per distortion level
            if prediction != olabel and prediction != -1:
                ASR_no_abstains[d] += 1

                if not target:
                    # Update avg certification radius (only for spoofed observations)
                    avg_radii_spoofed[d] += radius

            # Update ASR abstains per distortion level
            if prediction == -1:
                ASR_abstains[d] += 1

            # Update avg certification radius (excluding abstained radius of 0)
            if radius > 0:
                avg_radii_no_abstain[d] += radius
                radii_no_abstain_counts[d] += 1

            # Update avg certification radius (including abstained radius of 0)
            avg_radii_all[d] += radius

            l2_dist = torch.norm(perturbation).cpu().detach().item()
            if target:
                results.append([id_list_univ[img_index], olabel, target_label, prediction, radius, l2_dist])
            else:
                results.append([id_list_univ[img_index], olabel, prediction, radius, l2_dist])

            # ===== 3. Logging =====
            print("l2 norm distortion:{}".format(l2_dist))
            print(
                "linf norm distortion:{}".format(torch.norm(perturbation, float("inf")))
            )
            print(f"Pert min: {torch.min(perturbation)} | Pert max: {torch.max(perturbation)}")
            print(f"Adv min: {torch.min(perturbation + oimg)} | Adv max: {torch.max(perturbation + oimg)}")

            print("AFTER ATTACK before clearing:")
            print_memory()

            # Save images for comparison
            imsave(perturbation * 5, save_dir, if_pert=True, i=id_list_univ[img_index])
            imsave(perturbation + oimg, save_dir, if_pert=False, i=id_list_univ[img_index])

            del oimg, perturbation
            # clear the memory
            del olabel, base_classifier, prediction, radius
            torch.cuda.empty_cache()

            # Collect garbage
            gc.collect()

        print(f"Image {id_list_univ[img_index]} done for all distortions!")

    # print(f"Results saved to {args.output_path}.csv'")
    # print("**************** Summary ****************")
    # print("ASR vs N_total:", ASR, N_total)
    # print(f"ASR={ASR/N_total}, avg_radius={avg_radius/N_total}")

    # # Write summary to txt file
    # with open(f"spoofing_{args.classifier_base}_summary.txt", "w") as f:
    #     f.writelines(["**************** Summary ****************",
    #                   f"ASR vs N_total: {ASR} vs {N_total}",
    #                   f"ASR={ASR/N_total}, avg_radius={avg_radius/N_total}"])

    # Write summary to txt file
    fname = f"ours_summary_{args.classifier_base}_sigma_{sigma}_{args.starting_point}_{len(id_list_univ)}_images_new_mask.csv"
    summary_dict = {}
    summary_dict["Distortion limit"] = distortions
    summary_dict["Number of images"] = N_total
    summary_dict["ASR count"] = ASRs
    summary_dict["ASR"] = [each/N_total for each in ASRs]
    summary_dict["ASR count (abstain)"] = ASR_abstains
    summary_dict["ASR (abstain)"] = [each/N_total for each in ASR_abstains]
    summary_dict["Average Radius"] = [each/N_total for each in avg_radii_all]

    # Calculate radii excluding all abstains
    avg_radii_exc_abs = []
    for i, each in enumerate(avg_radii_no_abstain):
        if radii_no_abstain_counts[i] > 0:
            avg_radii_exc_abs.append(each/radii_no_abstain_counts[i])
        else:
            avg_radii_exc_abs.append(-1)
    summary_dict["Average Radius (excluding all abstains)"] = avg_radii_exc_abs

    if target:
        fname = "targeted_" + fname
        if args.obj_abstain == "y": # modify output name if objective is abstain
            fname = fname.split(".")[0] + "_abstain.csv"
        # Calculate radii (only spoofed instances | targeted)
        avg_radii_sp = []
        for i, each in enumerate(avg_radii_spoofed):
            if ASRs[i] > 0:
                avg_radii_sp.append(each/ASRs[i])
            else:
                avg_radii_sp.append(-1)
        summary_dict["Radius (spoofed)"] = avg_radii_sp
    else:
        summary_dict["ASR count (excluding all abstains)"] = ASR_no_abstains
        summary_dict["ASR (excluding all abstains)"] = [each/N_total for each in ASR_no_abstains]

        # Calculate radii (only spoofed instances | untargeted)
        avg_radii_sp = []
        for i, each in enumerate(avg_radii_spoofed):
            if ASR_no_abstains[i] > 0:
                avg_radii_sp.append(each/ASR_no_abstains[i])
            else:
                avg_radii_sp.append(-1)
        summary_dict["Radius (spoofed)"] = avg_radii_sp

    # Write summary to CSV
    pd.DataFrame(summary_dict).to_csv(
        fname, index=False
    )

    # Save the results as a CSV file
    output_path = f"ours_results_{args.classifier_base}_sigma_{sigma}_{args.starting_point}_{len(id_list_univ)}_images_new_mask.csv"
    if target:
        output_path = "targeted_" + output_path
        if args.obj_abstain == "y": # modify output name if objective is abstain
            output_path = output_path.split(".")[0] + "_abstain.csv"
    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            ["ID", "Ground Truth", "Target", "Prediction", "Spoofing Radius", "Distortion"] if target else \
            ["ID", "Ground Truth", "Prediction", "Spoofing Radius", "Distortion"]
        )
        writer.writerows(results)

    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    # Added by Tash for debugging
    # print(args.attack_type)

    # print(os.path.exists('/mnt/remote_datasets/CV/ImageNet/'))

    main(args)

