from data import load_data
from CNN_based.utils import Args
from CNN_based.models import pretrained_diffusion_classifer, Smooth
import os
import torch
import matplotlib.pyplot as plt
from torchvision import transforms


# Load data
dataset = 'imagenet'
batch_size=1
testloader, testset = load_data(dataset,batch_size=batch_size)

args, config = Args().get_args()
log_dir = os.path.join(args.image_folder, 'seed' + str(args.seed))
os.makedirs(log_dir, exist_ok=True)
args.log_dir = log_dir
# args = Args().get_args()
kwargs = vars(args)
print(kwargs)
print('\n',config)

sigma = 0.25
base_classifier = pretrained_diffusion_classifer(args,config)
base_classifier.reset_counter()
smoothed_classifier = Smooth(base_classifier,  num_classes=1000, sigma=sigma)


o = 100 #1200 #20000#568#45964 #4400#568 #32725#568 #20150 #3224 #18758 #32725# 15000 #
oimg, olabel = testset[o]
H,W = oimg.shape[1],oimg.shape[2]
oimg = torch.unsqueeze(oimg, 0).cuda()

N0=10#0
N=100#0
alpha=0.001
batch=60
clustering_method = None
idx = None
# with torch.no_grad():
#     prediction, radius,n0_predictions, n_predictions = smoothed_classifier.certify(oimg, N0, N, idx, alpha, batch, clustering_method)
# print('prediction={}, ground truth={}, radius={}'.format(prediction,olabel, radius))

x_pil = transforms.ToPILImage()(oimg[0].cpu())
# save image
x_pil.save('original_image.png')

prediction = smoothed_classifier.predict(oimg, N, alpha, batch)
print('prediction={}, ground truth={}'.format(prediction, olabel))
