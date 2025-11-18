import os
import torch
import pandas as pd
from utils import *

   
def get_parser():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--dataset', type=str, default='imagenet')
    parser.add_argument(
        "-i",
        "--image_folder",
        type=str,
        default="images_original",
        help="The folder name of samples",
    )

    return parser   

def main(args):
    batch_size=1
    dataset = args.dataset

    # Directory for saving images for comparison
    save_dir = args.image_folder

    classifier_bases = ["convolutional", "ensemble", "transformer"]
    sigmas = [0.25, 0.50, 1.0]
    for classifier_base in classifier_bases:
        for sigma in sigmas:

            # Choose image IDs (100 images for now)
            image_info = pd.read_csv(f"desired_image_info_for_exp/desired_images_info_{classifier_base}_{sigma}_{dataset}_batch_2.csv")
            id_list_univ = image_info["indices"].to_list().copy()
            id_list_univ = [int(each) for each in id_list_univ]

            # Get specified images in DataLoader
            _, testset = load_data(dataset, batch_size=batch_size,
                                            sample_indices=id_list_univ)

            for image_idx in range(len(id_list_univ)):
                oimg, _ = testset[image_idx]
                oimg = torch.unsqueeze(oimg, 0).cuda()

                # Save original images
                imsave(oimg, save_dir, is_org=True, i=id_list_univ[image_idx])    
        

if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()
    main(args)