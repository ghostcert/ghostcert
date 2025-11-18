import os
from glob import glob
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import os

class ImageNetSampleDataset(Dataset):
    def __init__(self, image_indices=[], transform=None):
        super().__init__()
        self.image_paths, self.labels = self.__get_img_names_and_classes(image_indices=image_indices)
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image from image path
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label
    
    def __get_img_names_and_classes(self, image_indices = []):
        '''
        This function obtains sorted image names as well as corresponding class labels
        '''
        # Paths to val images and val classes
        val_dir = "/mnt/remote_datasets/CV/ImageNet/val"
        val_class_dir = "imagenet_necessary_files/formatted_val_ground_truths.txt"

        # Get all class folders
        class_folders = [d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))]

        '''
        Obtain sorted list of images (sorted alphabetically)
        '''
        image_names = []

        # Get all image names
        count = 0
        for class_folder in class_folders:
            image_paths = glob(os.path.join(val_dir, class_folder, '*.JPEG'))
            for img_path in image_paths:
                count += 1
                num_chars = len(img_path)
                image_names.append((img_path[(num_chars - 28):num_chars],
                                    img_path[:(num_chars - 28)]))

        # Sort image names
        image_names.sort()

        # Set of all expected image names
        expected = {
            f"ILSVRC2012_val_{i:08d}.JPEG"
            for i in range(1, 50001)
        }

        # Your actual image names (just the base names)
        just_names = [name[0] for name in image_names]
        actual = set(just_names)  # If already just filenames

        # Find missing
        missing = expected.difference(actual)
        missing_indices = []
        for each in missing:
            missing_name_len = len(each)
            missing_index = int(each[(missing_name_len - 13):(missing_name_len - 5)]) - 1
            missing_indices.append(missing_index)

        image_names = [(dir + name) for (name, dir) in image_names]

        # Get ground truth
        with open(val_class_dir, "r") as class_label_file:
            lines = class_label_file.readlines()
            labels = [int(line.strip()) for line in lines]

            # Remove label for missing image
            for index in missing_indices:
                labels.pop(index)

        # Filter out all images apart from the ones corresponding to the supplied indices
        image_names = [image_names[index] for index in image_indices]
        labels = [labels[index] for index in image_indices]

        return image_names, labels