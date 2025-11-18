import os
import torch
import torch.nn.functional as F
import heapq
import numpy as np
import csv
import pandas as pd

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
    parser.add_argument('--dataset', type=str, default='imagenet')
    parser.add_argument('--starting_point', type=int, default=0)
    parser.add_argument('--ending_point', type=int, default=20)
    parser.add_argument('--targeted', type=str, default='n')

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
    image_info = pd.read_csv(f"desired_image_info_for_exp/desired_images_info_{args.classifier_base}_{sigma}_{dataset}.csv")
    id_list_univ = image_info["indices"].to_list().copy()
    id_list_univ = [int(each) for each in id_list_univ]

    # if len(id_list_univ) > (args.ending_point - args.starting_point):
    #     id_list_univ = id_list_univ[args.starting_point:args.ending_point].copy()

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
    N_total = 0
    k = 5  # Number of top masks to keep

    # Variables to keep track of mask / image metrics
    image_num_pixels = 0
    mask_pixels_list = []
    mask_image_ratios = []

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
        print(f"********* ID: {id_list_univ[img_index]}")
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

        # c1. Mask generation
        masks = mask_generator.generate(
            (oimg[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        )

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
        
        # Save mask / image ratio
        mask_single = mask[:, 0:1, :, :]  # keep channel 0, shape stays (1, 1, 224, 224)
        mask_num_pixels = (mask_single == 1).sum().item()
        image_num_pixels = oimg.numel() / 3 if image_num_pixels == 0 else image_num_pixels
        mask_image_ratio = mask_num_pixels / image_num_pixels
        
        # Append to corresponding list
        mask_pixels_list.append(mask_num_pixels)
        mask_image_ratios.append(mask_image_ratio)

        print(id_list_univ[img_index], mask_num_pixels,
                image_num_pixels, mask_image_ratio)

        del mask
        torch.cuda.empty_cache()

    # Store final mask / image ratio results
    df = pd.DataFrame()
    df["ID"] = id_list_univ
    df["Mask Size"] = mask_pixels_list
    df["Image Size"] = [image_num_pixels for _ in range(len(id_list_univ))]
    df["Ratio"] = mask_image_ratios

    # Directory for saving images for comparison
    save_dir = f"results_for_analysis/ours_{args.classifier_base}_sigma{sigma}_{len(id_list_univ)}_images.csv"
    df.to_csv(save_dir, index=False)


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    # Added by Tash for debugging
    # print(args.attack_type)

    # print(os.path.exists('/mnt/remote_datasets/CV/ImageNet/'))

    main(args)