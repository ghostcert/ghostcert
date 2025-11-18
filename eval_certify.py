from data import load_data
from CNN_based.utils import Args, imshow
from CNN_based.models import pretrained_diffusion_classifer, Smooth
from spoofing_attack import pgd_l2_noisy_single_batch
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
base_classifier2 = pretrained_diffusion_classifer(args,config)
base_classifier.reset_counter()
base_classifier2.reset_counter()
smoothed_classifier = Smooth(base_classifier2,  num_classes=1000, sigma=sigma)


o = 100 #1200 #20000#568#45964 #4400#568 #32725#568 #20150 #3224 #18758 #32725# 15000 #
oimg, olabel = testset[o]
H,W = oimg.shape[1],oimg.shape[2]
oimg = torch.unsqueeze(oimg, 0).cuda()

epsilon = 10 # L2 distance
lamda = 5e-1
num_iter = 50
batchsize= 3 #100
sigma = 0.25 #0.5 #0.1
target = False

N0=10#0
N=1000#0
alpha=0.001
batch=60
clustering_method = None
idx = None
# ===========================================

for i in range(1):
    # ===== -1. Double check Certification =====
    # prediction = smoothed_classifier.predict(torch.clamp(perturbation+oimg,0,1), N, alpha, batch)
    # prediction, radius = smoothed_classifier.certify(torch.clamp(oimg,0,1), N0, N, alpha, batch)
    # prediction, radius,n0_predictions, n_predictions = smoothed_classifier.certify(oimg, N0, N, idx, alpha, batch,clustering_method)
    # print('prediction={}, ground truth={}, radius={}'.format(prediction,olabel, radius))
    
    # ===== 1. attack =====
    y = torch.tensor([olabel]).cuda()
    perturbation =  pgd_l2_noisy_single_batch(base_classifier, oimg, y,target, epsilon, lamda, num_iter, batchsize,sigma)
    torch.cuda.empty_cache()
    # ===== 2. Certify =====
    # prediction = smoothed_classifier.predict(torch.clamp(perturbation+oimg,0,1), N, alpha, batch)
    # prediction, radius = smoothed_classifier.certify(torch.clamp(perturbation+oimg,0,1), N0, N, alpha, batch)
    with torch.no_grad():
        prediction, radius,n0_predictions, n_predictions = smoothed_classifier.certify(torch.clamp(perturbation+oimg,0,1), N0, N, idx, alpha, batch,clustering_method)
    print('prediction={}, ground truth={}, radius={}'.format(prediction,olabel, radius))
    
    # ===== 3. visualize =====
    print('l2 norm distortion:{}'.format(torch.norm(perturbation)))
    print('linf norm distortion:{}'.format(torch.norm(perturbation,float('inf'))))
    print(torch.min(perturbation+oimg),torch.max(perturbation+oimg))
    imshow(perturbation.cpu()*50)
    imshow((perturbation+oimg).cpu())