import torch
import csv
from torchvision import transforms
from models import pretrained_diffusion_classifer
from utils import *

import sys
sys.path.append('./DensePure')

from core import Smooth

# Load Arguments

args, config = Args().get_args()
log_dir = os.path.join(args.image_folder, 'seed' + str(args.seed))
os.makedirs(log_dir, exist_ok=True)
args.log_dir = log_dir
# args = Args().get_args()
kwargs = vars(args)
print(kwargs)
print('\n',config)

# Load model

sigma = 0.25
base_classifier = pretrained_diffusion_classifer(args,config)
base_classifier2 = pretrained_diffusion_classifer(args,config)
base_classifier.reset_counter()
base_classifier2.reset_counter()
smoothed_classifier = Smooth(base_classifier2,  num_classes=1000, sigma=sigma)


# Load data
dataset = 'imagenet'
batch_size=1
testloader, testset = load_data(dataset,batch_size=batch_size)

sigma = 0.25
base_classifier = pretrained_diffusion_classifer(args,config)
base_classifier.reset_counter()
smoothed_classifier = Smooth(base_classifier2,  num_classes=1000, sigma=sigma)

# Initialize variables
N0 = 10
N = 100
alpha = 0.001
batch = 50
clustering_method = None
idx = None
num_classes = 1000
samples_per_class = 5
collected_samples = {cls: [] for cls in range(num_classes)}

# Iterate through the dataset to collect samples
for i in range(len(testset)):
    img, label = testset[i]
    img = img.unsqueeze(0).cuda()
    if len(collected_samples[label]) < samples_per_class:
        with torch.no_grad():
            prediction, radius, n0_predictions, n_predictions = smoothed_classifier.certify(img, N0, N, idx, alpha, batch, clustering_method)
        if prediction != label:
            print('prediction={}, ground truth={}, radius={}'.format(prediction, label, radius))
            continue
        collected_samples[label].append((i, radius))
    if all(len(samples) >= samples_per_class for samples in collected_samples.values()):
        break

# Check if we have collected the required number of samples for each class
for cls, samples in collected_samples.items():
    if len(samples) < samples_per_class:
        print(f"Could not find {samples_per_class} samples for class {cls}")

# Save the collected samples as a CSV file
with open('collected_samples.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Class', 'ID', 'Radius'])
    for cls, samples in collected_samples.items():
        for sample in samples:
            writer.writerow([cls, sample[0], sample[1]])

print("Collected samples saved to 'collected_samples.csv'")


