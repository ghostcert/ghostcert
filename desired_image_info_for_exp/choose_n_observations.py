import pandas as pd
import numpy as np
from argparse import ArgumentParser

def main(args):
    # Necessary parameters
    num_of_observations = args.n
    classifier_base = args.classifier_base
    sigma = args.sigma
    dataset = args.dataset

    # Read appropriate file accordingly
    all_obs = pd.read_csv(f"desired_images_info_{classifier_base}_{sigma}_{dataset}.csv")

    # Choose n images with n unique certification radii
    while True:
        temp = all_obs.sample(n=num_of_observations, replace=False).copy()
        n_unique_radii = temp["cert_radius"].nunique()
        if n_unique_radii == num_of_observations:
            break
    
    # Export IDs to txt file
    with open(f"image_ids_{classifier_base}_{sigma}_{dataset}.txt", 'w') as f:
        ids = temp["indices"].copy().to_list()
        f.write("[" + ", ".join([str(id) for id in ids]) + "]")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--n", default=5)
    parser.add_argument("--classifier_base", default="convolutional")
    parser.add_argument("--sigma", default=0.25)
    parser.add_argument("--dataset", default="imagenet")

    args = parser.parse_args()

    main(args)