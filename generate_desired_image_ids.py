import os
import torch
import torch.nn.functional as F
from models import pretrained_diffusion_classifer
import heapq
import numpy as np
import csv
import pandas as pd

# from CNN_based.models import pretrained_diffusion_classifer
# from CNN_based.utils import *
import timm
from shadow_attack import *
from utils import *

from smoothing_ensembles.smooth_ensemble import SmoothEnsemble
from architectures import get_architecture

import sys
from smoothing_ensembles.smooth_ensemble import Ensemble

# for densepure defense
sys.path.append("./DensePure")

# for baselinse (original) certified random smoothing defense
sys.path.insert(0, './smoothing/code')

import core
import core_resnet

   
def get_parser():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])

    # diffusion models
    # parser.add_argument('--config', type=str, required=True, help='Path to the config file')
    # parser.add_argument('--config', type=str, default='/home/viet/Documents/GitHub/DensePure/run_scripts/imagenet.yml', required=True, help='Path to the config file')
    
    # Add dataset name as an argument
    parser.add_argument('--dataset', type=str, default='imagenet')

    # Add attention type as argument
    parser.add_argument("--attn_type", type=str, default="rollout", help="rollout or normal")

    # use correct SAM_path when running in different machines
    parser.add_argument('--SAM_path', type=str, default='sam_ckpt/sam_vit_h_4b8939.pth', help='Path to the SAM model')
    parser.add_argument('--output_path', type=str, default='spoofing_results.csv', help='Path to store results')

    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--exp', type=str, default='exp', help='Path for saving running related data.')
    parser.add_argument('--verbose', type=str, default='info', help='Verbose level: info | debug | warning | critical')
    parser.add_argument('-i', '--image_folder', type=str, default='images', help="The folder name of samples")
    parser.add_argument('--diffusion_type', type=str, default='guided_ddpm', help='[ddpm, sde]')
    parser.add_argument('--score_type', type=str, default='guided_diffusion', help='[guided_diffusion, score_sde]')
    parser.add_argument('--domain', type=str, default='imagenet', help='which domain: celebahq, cat, car, imagenet')
    parser.add_argument('--classifier_name', type=str, default='Eyeglasses', help='which classifier to use')
    parser.add_argument('--partition', type=str, default='val')
    parser.add_argument('--lp_norm', type=str, default='L2', choices=['Linf', 'L2'])

    # certified robustness
    parser.add_argument('--sigma', type=float, default=0.25, help='noise hyperparameter')
    parser.add_argument('--classifier_sigma', type=str, default=0.00, help='sigma for choosing classifier')
    parser.add_argument("--skip", type=int, default=100, help="how many examples to skip")
    parser.add_argument("--max", type=int, default=-1, help="stop after this many examples")
    parser.add_argument("--N0", type=int, default=100)
    parser.add_argument("--N", type=int, default=10000, help="number of samples to use")
    parser.add_argument("--alpha", type=float, default=0.001, help="failure probability")
    parser.add_argument("--certified_batch", type=int, default=16, help="batch size")
    parser.add_argument("--outfile", type=str, default='results/test5000', help="output file")
    
    # parser.add_argument('--use_id', action='store_true', help='evaluate specific sample')
    parser.add_argument('--use_id', action='store_false', help='evaluate specific sample')
    
    parser.add_argument("--sample_id", type=int, nargs='+', default=[0], help="sample id for evaluation")
    parser.add_argument("--certify_mode", type=str, default="purify", help="base, purify or both")
    parser.add_argument("--advanced_classifier", type=str, default="beit", help="vit")
    parser.add_argument("--vit_batch", type=int, default=0, help="batch size")
    parser.add_argument('--use_one_step', action='store_true', help='whether to use one step denoise')
    parser.add_argument('--use_parallel', action='store_true', help='whether to use multi gpus to compute radius')
    parser.add_argument('--save_predictions', action='store_true', help='whether to save predictions')
    parser.add_argument("--predictions_path", type=str, default='../npy', help="npy save file")
    parser.add_argument('--reverse_seed', type=int, default=3, help='reverse seed')
    
    # parser.add_argument('--use_t_steps', action='store_true', help='whether to use t steps denoise')
    parser.add_argument('--use_t_steps', action='store_false', help='whether to use t steps denoise')
    
    parser.add_argument('--num_t_steps', type=int, default=2, help='numbers of reverse t steps')
    parser.add_argument('--t_plus', type=int, default=0, help='perturbation of t')
    parser.add_argument('--t_total', type=int, default=4000, help='total t to reduce reverse t')
    parser.add_argument('--save_info', action='store_true', help='whether to save image logits')

    # beta version param
    parser.add_argument('--use_clustering', action='store_true', help='whether to use clustering when purifying')
    parser.add_argument('--clustering_batch', type=int, default=100)
    parser.add_argument("--clustering_method", type=str, default="none", help="classifier")

    parser.add_argument("--model_path", type=str, default="models/DensePure/pretrained/beit_large_patch16_512_pt22k_ft22kto1k.pth")
    parser.add_argument("--classifier_base", type=str, default="convolutional")

    # Argument to specify ensemble weights
    parser.add_argument(
        "--ensemble_weights",
        type=str,
        help="path to saved pytorch models of base classifiers",
        nargs="+",
    )

    # Argument to decide where to start choosing images from
    parser.add_argument("--start_image_index", type=int, default=0)

    return parser   

def main(args):
    batch_size=1
    id_list_univ = [i for i in range(49999)]
    id_list_univ = id_list_univ[args.start_image_index:49999]

    # Get specified images in DataLoader
    testloader, testset = load_data(args.dataset, batch_size=batch_size,
                                    sample_indices=id_list_univ)
    
    #============================================
    # 2. Load Arguments for smoothed_classifier
    #============================================
    config = make_config(args)
    log_dir = os.path.join(args.image_folder, 'seed' + str(args.seed))
    os.makedirs(log_dir, exist_ok=True)
    args.log_dir = log_dir

    # parameters required to make certified predictions
    N0=10#0
    N=1000#0
    alpha=0.001
    batch=100
    clustering_method = None
    idx = None
    
    # Load smoothed models
    sigma = args.sigma # load from args
    dataset = args.dataset # load from args

    smoothed_classifier = None
    base_classifier2 = load_model_for_shadow_attack(
        classifier_base=args.classifier_base,
        dataset=dataset,
        args=args,
        config=config,
        path=args.model_path
    )
    if args.classifier_base == "convolutional":
        # Convolutional (Resnet50)
        smoothed_classifier = core_resnet.Smooth(
            base_classifier2, num_classes=1000, sigma=sigma
        )
    elif args.classifier_base == "transformer":
        # Diffusion classifier
        smoothed_classifier = core.Smooth(
            base_classifier2, num_classes=1000, sigma=sigma    
        )
    else:
        smoothed_classifier = SmoothEnsemble(
            base_classifier2, num_classes=1000, sigma=sigma, aggregation_scheme=0
        )

    print("loaded smoothed classifier instance!")

    # Only consider images where prediction == ground_truth
    desired_images = []
    count = 0 # Required to stop when a certain number of correct predictions is obtained
    max_required = 100
    for image_idx in range(len(id_list_univ)):
        oimg, olabel = testset[image_idx]
        H,W = oimg.shape[1],oimg.shape[2]
        oimg = torch.unsqueeze(oimg, 0).cuda()

        # ===== 2. Certify =====
        with torch.no_grad():
            print("Certifying ...")
            if args.classifier_base == "transformer":
                prediction, radius, n0_predictions, n_predictions = (
                    smoothed_classifier.certify(
                        oimg,
                        N0,
                        N,
                        idx,
                        alpha,
                        batch,
                        clustering_method,
                    )
                )
            else:
                prediction, radius = smoothed_classifier.certify(x=oimg,
                                                                 n0=N0,
                                                                 n=N,
                                                                 alpha=alpha,
                                                                 batch_size=batch)
            print("Certified ...")
                
        # Check if prediction is the same as ground label and note down certification radius
        if prediction == olabel:
            desired_images.append((id_list_univ[image_idx], olabel, prediction, radius))
            count += 1
            print(f"Found {count} - {id_list_univ[image_idx]}!")
        else:
            print(f"{id_list_univ[image_idx]} not predicted correctly!")

        if count == max_required:
            break

    # Write desired image info into a csv
    image_indices = [each[0] for each in desired_images]
    image_truth_labels = [each[1] for each in desired_images]
    pred_labels = [each[2] for each in desired_images]
    radii = [each[3] for each in desired_images]

    # Create a csv of desired image information using pandas
    image_dict = {"indices": image_indices,
                  "ground_truth": image_truth_labels,
                  "pred_labels": pred_labels,
                  "cert_radius": radii}
    df = pd.DataFrame(image_dict)
    df.to_csv(f"desired_image_info_for_exp/desired_images_info_{args.classifier_base}_{sigma}_{args.dataset}_batch_2.csv", index=False)
    print("Saved image information as CSV!")
    
        

if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()
    main(args)