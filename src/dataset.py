#1 imports
import random
import numpy as np
import torch

from pathlib import Path

from scipy.ndimage import affine_transform
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from torchvision import transforms
from PIL import Image, ImageOps, ImageEnhance
from torchvision.datasets import VisionDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


#dataset configuration

DATASET_PATH = Path(
    r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x"
)

CLASS_FOLDERS = [
    "type1",
    "type2",
    "type3",
    "type4"
]

PATCH_SIZE = 14 #image patches in dinov2 vit-s/14
BATCH_SIZE = 1 #group of images processed at once
RANDOM_STATE = 42 #seed for splitting dataset

PADDING_COLOUR = (225, 225, 225) #white padding

#3 preprocessing
class ResizeAndPad:
    def __init__(self, size, fill=(225, 225, 225)):
        self.size = size
        self.fill = fill

    def __call__(self, image):
        image = ImageOps.pad(
            image,
            self.size,
            method=Image.Resampling.BICUBIC,
            color=self.fill
        )

        return image

#4 random transformations
class RandomRightAngleRotation:
    def __call__(self, image):
        angle = random.choice([0, 90, 180, 270])

        if angle == 90:
            image = image.transpose(Image.Transpose.ROTATE_90)
        elif angle == 180:
            image = image.transpose(Image.Transpose.ROTATE_180)
        elif angle == 270:
            image = image.transpose(Image.Transpose.ROTATE_270)

        return image

#5 saved image augmentation
def augment_image(image):
    #random horizontal and vertical flips
    if random.random() < 0.5:
        image = ImageOps.mirror(image)

    if random.random() < 0.5:
        image = ImageOps.flip(image)

    #random right angle rotation
    angle = random.choice([0, 90, 180, 270])
    if angle == 90:
        image = image.transpose(Image.Transpose.ROTATE_90)
    elif angle == 180:
        image = image.transpose(Image.Transpose.ROTATE_180)
    elif angle == 270:
        image = image.transpose(Image.Transpose.ROTATE_270)

    #small affine transformations
    affine_transform = transforms.RandomAffine(
        degrees=12,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05),
        shear=5,
        interpolation = transforms.InterpolationMode.BICUBIC,
        fill = PADDING_COLOUR
    )

    image = affine_transform(image)

    #brightness and contrast variation
    #image = ImageEnhance.Brightness(image).enhance(
        #random.uniform(0.9, 1.1))

    #image = ImageEnhance.Contrast(image).enhance(
        #random.uniform(0.9, 1.1))

    return image

AUGMENTED_PATH = DATASET_PATH.parent / "augmented_training_224"
TARGET_IMAGES_PER_CLASS = 600

def generate_augmented_images(dataset, train_indices):

    #create separate random generator for reproducibility
    random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    #create folders for each class
    for class_name in CLASS_FOLDERS:
        folder = AUGMENTED_PATH / class_name
        folder.mkdir(parents=True, exist_ok=True)

    #find training images belonging to each class
    for class_name, class_index in dataset.class_to_idx.items():
        class_indices = [
            index for index in train_indices
            if dataset.labels[index] == class_index
        ]

        original_count = len(class_indices)

        #calculate additional images needed
        additional_count = max(
            0,
            TARGET_IMAGES_PER_CLASS - original_count
        )

        print(f"\n{class_name}")
        print(f"Original training images: {original_count}")
        print(f"Augmented images to generate: {additional_count}")

        class_folder = AUGMENTED_PATH / class_name

        # Remove previous generated images to avoid duplicates
        for old_image in class_folder.glob("aug_*.png"):
            old_image.unlink()

        for i in range(additional_count):
            #randomly select original training image
            original_index = random.choice(class_indices)
            image_path = dataset.image_paths[original_index]

            #load original image
            with Image.open(image_path) as image:
                image = image.convert("RGB")

            #apply augmentation
            augmented_image = augment_image(image)

            #resize and pad to 224 x 224
            augmented_image = ImageOps.pad(
                augmented_image,
                (224, 224),
                method=Image.Resampling.BICUBIC,
                color=PADDING_COLOUR
            )

            # Save the augmented image
            save_path = class_folder / f"aug_{i:04d}.png"
            augmented_image.save(save_path)

        print(f"Augmented {class_name} class with {additional_count} images")


#6 normalisation
#changes numerical values of the image pixels
normalise = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

#7 evaluation preprocessing
eval_transform = transforms.Compose([
    ResizeAndPad((224, 224), fill=PADDING_COLOUR),
    transforms.ToTensor(),
    normalise
])

#8 training preprocessing
#similar to evaluation pipeline but adds random augmentation
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    RandomRightAngleRotation(),
    ResizeAndPad((224, 224), fill=PADDING_COLOUR),
    transforms.ToTensor(),
    normalise
])

#9 dataset
#inherit from pytorch dataset
class CancerCellDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir #where images are stored
        self.transform = transform #which pipeline to use

        self.image_paths = [] #paths to images
        self.labels = [] #numerical label to each image

        #creating class labels
        #creates dictionary that maps class name to number
        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(CLASS_FOLDERS)
        }

        #find images in each class's RGB folder
        for class_name in CLASS_FOLDERS:
            rgb_folder = (self.root_dir / class_name / "rgb")

            #checks whether folder exists
            if not rgb_folder.exists():
                raise FileNotFoundError(f"Folder not found: {rgb_folder}"
                )

            #finding image files
            image_files = sorted([
                file for file in rgb_folder.iterdir()
                if file.suffix.lower() in{
                    ".tif", ".tiff", ".png"
                }
            ])

            print(f"\nClass: {class_name}")
            print(f"Folder searched: {rgb_folder}")
            print(f"Folder exists: {rgb_folder.exists()}")
            print(f"Images found: {len(image_files)}")

            label = self.class_to_idx[class_name]

            #for each image we store its file path and label
            for image_path in image_files:
                self.image_paths.append(image_path)
                self.labels.append(label)

        print(f"Dataset loaded: {len(self.image_paths)} images")

    def __len__(self):
        #tells how many images are in the dataset
        return len(self.image_paths)

    def __getitem__(self, index):
        #retrieves image path and label at index
        image_path = self.image_paths[index]
        label = self.labels[index]

        #load image
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        #apply preprocessing and augmentation
        if self.transform is not None:
            image = self.transform(image)

        return image, label


# Dataset for saved augmented images
class AugmentedImageDataset(Dataset):

    def __init__(self, root_dir, class_to_idx, transform=None):

        self.image_paths = []
        self.labels = []
        self.transform = transform

        for class_name, class_index in class_to_idx.items():

            class_folder = root_dir / class_name

            image_files = sorted(class_folder.glob("*.png"))

            for image_path in image_files:
                self.image_paths.append(image_path)
                self.labels.append(class_index)

        print(f"\nSaved augmented dataset: {len(self.image_paths)} images")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.labels[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label

#10 creating the dataset
train_full_dataset = CancerCellDataset(
    root_dir=DATASET_PATH,
    transform = eval_transform
) #creates a dataset containing all images using training transformations

eval_full_dataset = CancerCellDataset(
    root_dir=DATASET_PATH,
    transform = eval_transform
)#creates another dataset containing all images using evaluation transformations

labels = train_full_dataset.labels

#11 splitting the dataset
#creating indices
indices = list(range(len(train_full_dataset)))

#first split for training, 70%
train_indices, remaining_indices = train_test_split(
    indices,
    test_size=0.3,
    random_state=RANDOM_STATE,
    stratify=labels, #class proportions are maintained in each split
)

#second split
#retrieve remaining labels
remaining_labels = [
    labels[index]
    for index in remaining_indices
]


#gives 15% validation and 15% test
val_indices, test_indices = train_test_split(
    remaining_indices,
    test_size=0.5,
    random_state=RANDOM_STATE,
    stratify=remaining_labels
)

#12 generate augmented images
generate_augmented_images(
    train_full_dataset,
    train_indices
)

# Load saved augmented images
augmented_dataset = AugmentedImageDataset(
    root_dir=AUGMENTED_PATH,
    class_to_idx=train_full_dataset.class_to_idx,
    transform=eval_transform
)

# create training dataset containing original + augmented images
train_dataset = ConcatDataset([
    Subset(train_full_dataset, train_indices),
    augmented_dataset
])

# Validation and test remain unchanged
val_dataset = Subset(
    eval_full_dataset,
    val_indices
)

test_dataset = Subset(
    eval_full_dataset,
    test_indices
)

#13 creating dataloaders
#manages how images are delivered to the model

#creates a pytorch random number generator and gives it a seed
generator = torch.Generator()
generator.manual_seed(RANDOM_STATE)

#create training loader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

#create validation loader
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    generator=generator
)

#create test loader
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    generator=generator
)

#14 dataset diagnostics
def show_dataset_information():

    print("Class Distribution")
    #printing class counts
    #loops through class to label dictionary
    for class_name, class_index in(
        train_full_dataset.class_to_idx.items()
    ):
        count=labels.count(class_index) #how many times label appears in dataset
        print(f"{class_name}: {count}")

    print("\nDataset Split")
    print(f"Training Images: {len(train_dataset)}")
    print(f"Validation Images: {len(val_dataset)}")
    print(f"Test Images: {len(test_dataset)}")

    #checking a batch
    images, labels_batch = next(iter(train_loader))

def display_preprocessed_images():

    #images are normalised so it needs to be reverse before displaying them
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    class_names = ["type1", "type2", "type3", "type4"]

    fig, axes = plt.subplots(
        1, 4,
        figsize=(14, 5))

    for i, ax in enumerate(axes):
        images, labels_batch = next(iter(train_loader))

        image = images[0].permute(1, 2, 0).numpy() #rearranges dimensions

        image = std * image + mean
        image = np.clip(image, 0, 1)#ensures displayed pixel values remain between 0 and 1

        label = labels_batch[0].item()

        ax.imshow(image)
        ax.axis("off")
        ax.set_title(class_names[label])

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    show_dataset_information()
    display_preprocessed_images()