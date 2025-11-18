import argparse
import yaml
import os
import random
import torch
import torch.nn as nn
from torchvision.utils import save_image
from torchvision import datasets, transforms, models
import torch.utils.data as data
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from skimage.measure import find_contours
import colorsys
import cv2
from torchvision.utils import save_image
import torch.nn.functional as F
from timm.models.layers import PatchEmbed
from torchvision.models.feature_extraction import create_feature_extractor
from attention import extract_attention, create_attn_mask, rollout
from timm.models.vision_transformer import VisionTransformer
import sys
from imagenet_selective_loading import ImageNetSampleDataset

# import models_vit
sys.path.append("./SmoothGradCAMplusplus")


from cam import GradCAM


def load_data(dataset, data_path=None, batch_size=1, sample_indices = []):
    if dataset == "imagenet" and data_path == None:
        # data_path = "/data/datasets/CV/ImageNet/ImageNet_val_pics/"
        print("Not using previous approach")
    elif dataset == "cifar10" and data_path == None:
        data_path = "../datasets/cifar10"

    if dataset == "cifar10":
        transform = transforms.Compose([transforms.ToTensor()])
        testset = datasets.CIFAR10(
            root=data_path, train=False, download=True, transform=transform
        )
        testloader = data.DataLoader(
            testset, batch_size=batch_size, shuffle=False, num_workers=2
        )

    # loading dataset for DensePure = BEIT + Diffusion denoiser
    elif dataset == "imagenet":
        transform = transforms.Compose(
            [
                # other models use standard size = 224
                transforms.Resize(256),
                transforms.CenterCrop(224),
                # "DensePure" method - for BEiT classifier
                # size=256 if BEiT requires size=512
                # transforms.Resize(256, interpolation=3),
                # transforms.CenterCrop(256),
                transforms.ToTensor(),
            ]
        )

        # for debug mode => need to open and stand at the folder which is the parent folder need to debug
        # e.g. vscode => open at "breaking_certify_defense" not "GitHub" if wanna debug files in the "breaking..." folder
        # testset = datasets.ImageNet(root=data_path, split="val", transform=transform)

        # Commented the following code out since the datapath already contains val images
        # # Load validation data
        # testset = datasets.ImageNet(
        #     root="/data/datasets/CV/ImageNet/", split="val", transform=transform
        # )

        # Loading test set (validation data)
        testset = ImageNetSampleDataset(sample_indices,
                                        transform=transform)

        testloader = data.DataLoader(
            testset, batch_size=batch_size, shuffle=False, num_workers=2
        )

    return testloader, testset


def imshow(img):
    fig, ax = plt.subplots(figsize=(7, 7))
    if len(img.shape) < 4:
        img = img.unsqueeze(0)

    npimg = img[0].cpu().numpy()
    npimg = np.transpose(npimg, (1, 2, 0))

    ax.imshow(npimg)
    plt.axis("off")
    plt.show()


def show_anns(anns):
    if len(anns) == 0:
        return

    np.random.seed(0)

    sorted_anns = sorted(anns, key=(lambda x: x["area"]), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones(
        (
            sorted_anns[0]["segmentation"].shape[0],
            sorted_anns[0]["segmentation"].shape[1],
            4,
        )
    )
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann["segmentation"]
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
        # print(img[m])
    ax.imshow(img)
    return img


def apply_mask(image, mask, color, alpha=0.5):
    for c in range(3):
        image[:, :, c] = (
            image[:, :, c] * (1 - alpha * mask) + alpha * mask * color[c] * 255
        )
    return image


def random_colors(N, bright=True):
    """
    Generate random colors.
    """
    brightness = 1.0 if bright else 0.7
    hsv = [(i / N, 1, brightness) for i in range(N)]
    colors = list(map(lambda c: colorsys.hsv_to_rgb(*c), hsv))
    random.shuffle(colors)
    return colors


def display_instances(
    image, mask, fname="test", figsize=(5, 5), blur=False, contour=True, alpha=0.5
):
    fig = plt.figure(figsize=figsize, frameon=False)
    ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    fig.add_axes(ax)
    ax = plt.gca()

    N = 1
    mask = mask[None, :, :]
    # Generate random colors
    colors = random_colors(N)

    # Show area outside image boundaries.
    height, width = image.shape[:2]
    margin = 0
    ax.set_ylim(height + margin, -margin)
    ax.set_xlim(-margin, width + margin)
    ax.axis("off")
    masked_image = image.astype(np.uint32).copy()
    for i in range(N):
        color = colors[i]
        _mask = mask[i]
        if blur:
            _mask = cv2.blur(_mask, (10, 10))
        # Mask
        masked_image = apply_mask(masked_image, _mask, color, alpha)
        # Mask Polygon
        # Pad to ensure proper polygons for masks that touch image edges.
        if contour:
            padded_mask = np.zeros((_mask.shape[0] + 2, _mask.shape[1] + 2))
            padded_mask[1:-1, 1:-1] = _mask
            contours = find_contours(padded_mask, 0.5)
            for verts in contours:
                # Subtract the padding and flip (y, x) to (x, y)
                verts = np.fliplr(verts) - 1
                p = Polygon(verts, facecolor="none", edgecolor=color)
                ax.add_patch(p)
    ax.imshow(masked_image.astype(np.uint8), aspect="auto")
    fig.savefig(fname)
    print(f"{fname} saved.")
    return


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def imsave(img, save_dir, if_pert=True, i=0, is_org=False, is_mask=False):
    os.makedirs(save_dir, exist_ok=True)

    if is_org:
        # Save original image based on the parameter is_org
        save_image(img.squeeze(0), f"{save_dir}/org_image_{i}.png")
    elif is_mask:
        save_image(img.squeeze(0), f"{save_dir}/mask_image_{i}.png")
    else:
        # save image png
        if if_pert:
            save_image(img.squeeze(0), f"{save_dir}/pert_only_{i}.png")
        else:
            save_image(img.squeeze(0), f"{save_dir}/pert_image_{i}.png")


def grad_cam(model, img):

    H, W = img.shape[2], img.shape[3]

    # the target layer you want to visualize, it can be varied model by model
    target_layer = model[1].module.layer4[-1].conv3

    wrapped_model = GradCAM(model, target_layer)
    x_cam, _ = wrapped_model(img)
    salient_map = F.interpolate(
        x_cam, size=(H, W), mode="bilinear", align_corners=False
    )

    return salient_map.detach().cpu().numpy()


def grad_cam_ensemble(model, img):

    H, W = img.shape[2], img.shape[3]
    final_map = None
    for mini_model in model.base_classifiers:
        target_layer = mini_model[1].module.layer4[-1].conv3
        wrapped_model = GradCAM(mini_model, target_layer)
        x_cam, _ = wrapped_model(img)
        salient_map = F.interpolate(
            x_cam, size=(H, W), mode="bilinear", align_corners=False
        )
        if final_map is None:
            final_map = salient_map
        else:
            final_map += salient_map
    final_map /= len(model.base_classifiers)
    return final_map.detach().cpu().numpy()


def attention_map(
    model, feature_extractor, img, type="rollout", layer_num=16
) -> np.ndarray:
    if type == "rollout":
        # attention rollout
        x = torch.nn.functional.interpolate(img, size=(512, 512), mode="bicubic")
        att_mat = extract_attention(model, feature_extractor, x)
        attn_map = rollout(att_mat, 0.8, "min")

    else:
        # usual attention map
        x = torch.nn.functional.interpolate(img, size=(512, 512), mode="bicubic")
        att_mat = extract_attention(model, feature_extractor, x)
        attn_masks = []
        for attt in att_mat:
            mask = create_attn_mask(attt)
            attn_masks.append(mask)

        attn_map = attn_masks[layer_num]

    return attn_map


def attention_map_dmae(
    model, feature_extractor, img, type="rollout", layer_num=16
) -> np.ndarray:
    if type == "rollout":
        # attention rollout
        x = img
        print(x.shape)
        att_mat = extract_attention(model, feature_extractor, x)
        attn_map = rollout(att_mat, 0.8, "min")

    else:
        # usual attention map
        att_mat = extract_attention(model, feature_extractor, x)
        attn_masks = []
        for attt in att_mat:
            mask = create_attn_mask(attt)
            attn_masks.append(mask)

        attn_map = attn_masks[layer_num]

    return attn_map


def load_model(classifier_base, dataset, args, config, path=None):
    # set number of classes
    if dataset == "imagenet":
        num_classes = 1000
    elif dataset == "cifar10":
        num_classes = 10

    # load base classifier
    if classifier_base == "transformer":
        from models import pretrained_diffusion_classifer

        base_classifier = pretrained_diffusion_classifer(args, config, path)
        base_classifier.reset_counter()

    elif classifier_base == "convolutional":
        sys.path.append("./smoothing/code")
        from architectures import get_architecture

        checkpoint = torch.load(path)

        base_classifier = get_architecture(checkpoint["arch"], dataset)
        base_classifier.load_state_dict(checkpoint["state_dict"])
        base_classifier.eval()

    elif classifier_base == "dmae":
        base_classifier = models_vit.__dict__["vit_base_patch16"](
            num_classes=1000,
            drop_path_rate=0.1,
            global_pool=True,
        )
        state_dict = base_classifier.state_dict()
        checkpoint_model = torch.load(path)
        for k in ["head.weight", "head.bias"]:
            if (
                k in checkpoint_model
                and checkpoint_model[k].shape != state_dict[k].shape
            ):
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
        base_classifier.load_state_dict(checkpoint_model, strict=False)
        base_classifier.eval().cuda()

    else:
        sys.path.append("./smoothing_ensembles")
        base_classifiers = []
        from architectures import get_architecture

        for single_path in args.ensemble_weights:
            checkpoint = torch.load(single_path)
            base_classifier = get_architecture(checkpoint["arch"], dataset)
            base_classifier.load_state_dict(checkpoint["state_dict"])
            base_classifier.eval()
            base_classifiers.append(base_classifier)
        return base_classifiers

    return base_classifier

def load_model_for_shadow_attack(classifier_base, dataset, args, config, path=None):
    '''
    A function similar to the load_model() function, but is intended for use for the shadow attack.
    '''
    if classifier_base == "convolutional":
        # Convolutional (Resnet50)

        # Required imports and path appending
        from architectures import get_architecture
        sys.path.append("./smoothing/code")

        cnn_checkpoint = torch.load(args.model_path)
        base_classifier = get_architecture(cnn_checkpoint["arch"], dataset)
        base_classifier.load_state_dict(cnn_checkpoint["state_dict"])
        base_classifier.eval()
        return base_classifier
        # smoothed_classifier = SmoothEnsemble(
        #     base_classifier, 1000, args.sigma, aggregation_scheme=0
        # )
    elif classifier_base == "transformer":
        from models import pretrained_diffusion_classifer

        # Diffusion classifier
        base_classifier = pretrained_diffusion_classifer(args,config,model_path=args.model_path)
        base_classifier.reset_counter()
        return base_classifier
        # smoothed_classifier = Smooth(base_classifier, num_classes=1000, sigma=args.sigma)
    else:
        # Required imports and path appends
        from architectures import get_architecture
        sys.path.append("./smoothing_ensembles")

        base_classifiers = []

        for single_path in args.ensemble_weights:
            checkpoint = torch.load(single_path)
            base_classifier = get_architecture(checkpoint["arch"], dataset)
            base_classifier.load_state_dict(checkpoint["state_dict"])
            base_classifier.eval()
            base_classifiers.append(base_classifier)
        return base_classifiers


def load_smooth_model(
    base_classifier,
    classifier_base,
    args,
    config,
    num_classes,
    sigma,
    aggregation_scheme,
):
    if classifier_base == "transformer":
        sys.path.append("./DensePure")
        from core import Smooth

        smoothed_classifier = Smooth(base_classifier, num_classes, sigma)

    elif classifier_base == "ensemble":
        sys.path.append("./smoothing_ensembles")
        from smooth_ensemble import SmoothEnsemble

        smoothed_classifier = SmoothEnsemble(
            base_classifier, num_classes, sigma, aggregation_scheme=0
        )

    elif classifier_base == "dmae":
        sys.path.append("./dmae/util")
        from smooth import Smooth

        smoothed_classifier = Smooth(base_classifier, num_classes, sigma)
    else:
        sys.path.append("./smoothing/code")
        from core_resnet import Smooth

        smoothed_classifier = Smooth(base_classifier, num_classes, sigma)

    return smoothed_classifier

def normalize_tensor(X: torch.Tensor):
    """
    Normalizes X such that X would be in the range [0, 1]

    Args:
        X (torch.Tensor): The input tensor.

    returns:
        torch.Tensor: The normalized tensor.
    """
    n_dims = len(X.shape)
    temp = X.detach().clone()
    for ch in range(3):
        if n_dims > 3:
            # If there is an additional batch dimension at the start
            min_val = temp[:, ch, :, :].min()
            max_val = temp[:, ch, :, :].max()
            temp[:, ch, :, :] -= min_val
            temp[:, ch, :, :] /= (max_val - min_val)
            print(X[:, ch, :, :])
            print(temp[:, ch, :, :])
        else:
            # If there is no batch dimension at the start
            min_val = temp[ch, :, :].min()
            max_val = temp[ch, :, :].max()
            temp[ch, :, :] -= min_val
            temp[ch, :, :] /= (max_val - min_val)
            print(X[ch, :, :])
            print(temp[ch, :, :])
    return temp


# ================================================


def make_config(args):
    # parse config file
    path = "imagenet.yml"
    with open(os.path.join("configs", path), "r") as f:
        config = yaml.safe_load(f)
    # new_config = utils.dict2namespace(config)
    new_config = dict2namespace(config)

    args.image_folder = os.path.join(args.exp, args.image_folder)
    os.makedirs(args.image_folder, exist_ok=True)

    # add device
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # logging.info("Using device: {}".format(device))
    new_config.device = device

    # set random seed
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = True

    return new_config


class shadow_Args:
    def __init__(self):
        self.args = self._get_parser().parse_args()
        # to be used in Notebook => need to add -> ''
        # self.args = self._get_parser().parse_args('')

    @staticmethod
    def _get_parser():
        parser = argparse.ArgumentParser(description="Breaking Certifiable Defenses")
        parser.add_argument(
            "-g",
            "--sigma",
            type=float,
            default=0.25,
            help="Noise sigma hyper-parameter",
        )  # it should be equal to sigma used for smoothed classifier
        parser.add_argument(
            "-b", "--batch", type=int, default=400, help="Batch size"
        )  #
        parser.add_argument(
            "-n", "--steps", default=300, type=int, help="#PGD steps"
        )  #

        parser.add_argument(
            "-l", "--lr", type=float, default=0.1, help="Learning rate for attack"
        )
        # parser.add_argument('-r', '--duplicate_rgb', type=str2bool, default=True, help='Duplicate one Channel to RGB?')
        parser.add_argument("-t", "--tv_lam", type=float, default=0.3, help="TV-Lambda")
        parser.add_argument(
            "-e", "--ch_lam", type=float, default=1.0, help="Channels Lambda"
        )
        parser.add_argument(
            "-s", "--dissim_lam", type=float, default=0.5, help="Sim Lambda"
        )

        return parser

    def get_args(self):
        return self.args

    def get_name(self):
        return "_".join(["{}{}".format(k[0], v) for k, v in vars(self.args).items()])


class ViTFeatureExtractor(nn.Module):
    def __init__(self, model: VisionTransformer, return_nodes: list):
        super(ViTFeatureExtractor, self).__init__()
        self.model = model
        self.return_nodes = return_nodes

    def forward(self, x):
        # Resize the input image to 224x224
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)

        features = {}
        for name, module in self.model.named_modules():
            x = module(x)
            if name in self.return_nodes:
                features[name] = x
        return features
