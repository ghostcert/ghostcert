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

    # Add dataset name as an argument
    parser.add_argument('--dataset', type=str, default='imagenet')
    parser.add_argument('--targeted', type=str, default='n')
    parser.add_argument('--obj_abstain', type=str,
                        default="n", help="decide if objective is spoofing or to abstain") # y for abstain objective (experimental), n otherwise

    return parser   

def print_memory(tag=""):
    '''
    Function to display memory usage.
    '''
    print(f"[{tag}] Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB | Reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

    
def main(args):

    #============================================
    # 1. Load data
    #============================================
    dataset = args.dataset
    sigma = args.sigma # load from args
    batch_size=1
    
    # Choose image IDs (100 images for now)
    image_info = pd.read_csv(f"desired_image_info_for_exp/desired_images_info_{args.classifier_base}_{sigma}_{dataset}.csv")
    id_list_univ = image_info["indices"].to_list().copy()
    id_list_univ = [int(each) for each in id_list_univ]
    # id_list_univ = [34]

    # Get specified images in DataLoader
    testloader, testset = load_data(dataset, batch_size=batch_size,
                                    sample_indices=id_list_univ)

    #============================================
    # 2. Load Arguments for smoothed_classifier
    #============================================
    config = make_config(args)
    log_dir = os.path.join(args.image_folder, 'seed' + str(args.seed))
    os.makedirs(log_dir, exist_ok=True)
    args.log_dir = log_dir

    #============================================
    # 3. Load model and create smoothed_classifier
    #============================================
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

    #============================================
    # 4. Attack setup (configure)
    #============================================
    N_total = 0
    # avg_radius = 0
    # ASR = 0

    avg_radius_all = 0

    # Counter to use to calculate avg radii (excluding all abstains)
    radius_no_abstain_count = 0

    avg_radius_no_abstain = 0
    avg_radius_spoofed = 0
    ASR = 0
    ASR_abstain = 0
    ASR_no_abstain = 0

    target = False if args.targeted == 'n' else True

    N0=10#0
    N=1000#0
    alpha=0.001
    batch=20
    clustering_method = None
    idx = None
    results = []

    # shadow_args = shadow_Args().get_args()
    # shadow_args.sigma = args.sigma
    # kwargs = vars(shadow_args)
    if target == False:
        print("RUNNING ATTACK WITH UNTARGETTED SETTING")
    else:
        print("RUNNING ATTACK WITH TARGETTED SETTING")

    #============================================
    # 5. Attack Eval 
    #============================================
    # Loop over eval-set
    for image_idx in range(len(id_list_univ)):
        # a. Load input
        N_total += 1 
        oimg, olabel = testset[image_idx]
        H,W = oimg.shape[1],oimg.shape[2]
        oimg = torch.unsqueeze(oimg, 0).cuda()

        # b. Reload model each iteration due to deleting model after attack for memory saving
        base_classifier = load_model_for_shadow_attack(
            classifier_base=args.classifier_base,
            dataset=dataset,
            args=args,
            config=config,
            path=args.model_path
        )

        # Handle case for ensembled models
        if args.classifier_base == "ensemble":
            base_classifier = Ensemble(base_classifier)


        # ====================================================================================================
        # ======================  Spoofing_attack = generate spoofing certificate  ===========================
        # ====================================================================================================

        # ===== 1. attack =====
        y = None
        target_label = None
        if target:
            start = image_idx
            while True:
                _, target_label = testset[start]
                if target_label != olabel:
                    y = target_label
                    break
                start = (start + 1) % len(id_list_univ)
        else:
            y = olabel

        attack = SmoothAttack(base_classifier)

        # Select shadow attack perturbation based on base model type
        perturbation = None
        
        print_memory()
        if args.classifier_base == "transformer":
            if args.obj_abstain == "n":
                perturbation = attack.perturb_densepure(
                    x=oimg[0], y=y, target = target,
                    sigma=sigma, batch=100, steps=80,
                    tv_lam=0.3, ch_lam=1.0, dissim_lam=0.5
                )
            else:
                # Abstain objective for densepure (experimental - not used)
                perturbation = attack.perturb_densepure_abstain(
                    x=oimg[0], y=y, target = target,
                    sigma=sigma, batch=100, steps=80,
                    tv_lam=0.3, ch_lam=1.0, dissim_lam=0.5
                )
        else:
            if args.obj_abstain == "y":
                # Abstain objective (experimental - not used)
                perturbation = attack.perturb_abstain(
                    x=oimg[0], y=y, target=target,
                    sigma=sigma, batch=100, steps=80,
                    tv_lam=0.3, ch_lam=1.0, dissim_lam=0.5
                )
            else:
                perturbation = attack.perturb(
                    x=oimg[0], y=y, target=target,
                    sigma=sigma, batch=100, steps=80,
                    tv_lam=0.3, ch_lam=1.0, dissim_lam=0.5
                )
        
        torch.cuda.empty_cache()
        print_memory()
        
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
                prediction, radius = smoothed_classifier.certify(x=torch.clamp(perturbation + oimg, 0, 1),
                                                                 n0=N0,
                                                                 n=N,
                                                                 alpha=alpha,
                                                                 batch_size=batch)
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

        # Clear Cuda cache
        torch.cuda.empty_cache()
        
        # Update ASR per distortion level (includes abstains)
        # Update ASR per distortion level (includes abstains)
        if target:
            if prediction == target_label:
                ASR += 1

                # Update avg certification radius (only for spoofed observations | targeted)
                avg_radius_spoofed += radius
        else:
            if prediction != olabel:
                ASR += 1
        
        # Update ASR no abstains per distortion level
        if prediction != olabel and prediction != -1:
            ASR_no_abstain += 1

            if not target:
                # Update avg certification radius (only for spoofed observations)
                avg_radius_spoofed += radius

        # Update ASR abstains per distortion level
        if prediction == -1:
            ASR_abstain += 1

        # Update avg certification radius (excluding abstained radius of 0)
        if radius > 0:
            avg_radius_no_abstain += radius
            radius_no_abstain_count += 1

        # Update avg certification radius (including abstained radius of 0)
        avg_radius_all += radius

        l2_dist = torch.norm(perturbation).cpu().detach().item()
        if target:
            results.append([id_list_univ[image_idx], olabel, target_label, prediction, radius, l2_dist])
        else:
            results.append([id_list_univ[image_idx], olabel, prediction, radius, l2_dist])
        
        # ===== 3. Logging =====
        print('l2 norm distortion:{}'.format(l2_dist))
        print('linf norm distortion:{}'.format(torch.norm(perturbation,float('inf'))))
        
        print(f"Pert min: {torch.min(perturbation)} | Pert max: {torch.max(perturbation)}")
        print(f"Adv min: {torch.min(perturbation + oimg)} | Adv max: {torch.max(perturbation + oimg)}")
        
        # save image with perturbation
        save_dir = os.path.join(args.image_folder, f'vanilla_shadow_attack_{args.classifier_base}_sigma{sigma}_seed{args.seed}')

        # Save images for comparison
        imsave(perturbation * 5, save_dir, if_pert=True, i=id_list_univ[image_idx])
        imsave(perturbation + oimg, save_dir, if_pert=False, i=id_list_univ[image_idx])
    
    # # Write summary to txt file
    # fname = f"baseline_shadow_{args.classifier_base}_summary.txt"
    # with open(fname, "w") as f:
    #     f.writelines(["**************** Summary ****************",
    #                   f"ASR vs N_total: {ASR} vs {N_total}",
    #                   f"ASR={ASR/N_total}, avg_radius={avg_radius/N_total}"])

    # Save the results as a CSV file
    output_path = f"vanilla_shadow_results_{args.classifier_base}_sigma_{args.sigma}_{len(id_list_univ)}_images.csv"
    if args.obj_abstain == "y": # modify output name if objective is abstain
        output_path = f"vanilla_shadow_results_{args.classifier_base}_sigma_{args.sigma}_{len(id_list_univ)}_images_abstain.csv"
    if target:
        output_path = "targeted_" + output_path
    with open(output_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            ["ID", "Ground Truth", "Target", "Prediction", "Spoofing Radius", "Distortion"] if target else \
            ["ID", "Ground Truth", "Prediction", "Spoofing Radius", "Distortion"]
        )
        writer.writerows(results)

    # print(f"Results saved to {output_path}")
    # Calculate radii excluding all abstains
    # Write summary to txt file
    fname = f"vanilla_shadow_summary_{args.classifier_base}_sigma_{sigma}_{len(id_list_univ)}_images.csv"
    if args.obj_abstain == "y": # modify file name if objective is abstain
        fname = f"vanilla_shadow_summary_{args.classifier_base}_sigma_{sigma}_{len(id_list_univ)}_images_abstain.csv"
    summary_dict = {}
    summary_dict["Number of images"] = N_total
    summary_dict["ASR count"] = [ASR]
    summary_dict["ASR"] = [ASR/N_total]
    summary_dict["ASR count (abstain)"] = [ASR_abstain]
    summary_dict["ASR (abstain)"] = [ASR_abstain/N_total]
    summary_dict["Average Radius"] = [avg_radius_all/N_total]


    # Calculate radii excluding all abstains
    if radius_no_abstain_count > 0:
        avg_radius_exc_abs = avg_radius_no_abstain/radius_no_abstain_count
    else:
        avg_radius_exc_abs = -1
    summary_dict["Average Radius (excluding all abstains)"] = avg_radius_exc_abs

    if target:
        fname = "targeted_" + fname

        # Calculate radii (only spoofed instances | targeted)
        avg_radii_sp = []
        if ASR > 0:
            avg_radius_sp = avg_radius_spoofed/ASR
        else:
            avg_radius_sp = -1
        summary_dict["Radius (spoofed)"] = avg_radius_sp
    else:
        summary_dict["ASR count (excluding all abstains)"] = [ASR_no_abstain]
        summary_dict["ASR (excluding all abstains)"] = [ASR_no_abstain/N_total]

        # Calculate radii (only spoofed instances)
        if ASR_no_abstain > 0:
            avg_radius_sp = avg_radius_spoofed/ASR_no_abstain
        else:
            avg_radius_sp = -1
        summary_dict["Radius (spoofed)"] = avg_radius_sp

    # Write summary to CSV
    pd.DataFrame(summary_dict).to_csv(
        fname, index=False
    )
    
 
if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()
    main(args)