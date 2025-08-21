import os.path as osp

import PIL.Image as PImage
from torchvision.datasets.folder import DatasetFolder, IMG_EXTENSIONS
from torchvision.transforms import InterpolationMode, transforms
import random
import os
from torch.utils.data import Dataset, Subset, random_split

VAL_SPLIT_RATIO = 0.2

class ClassAlignedPairedDataset(Dataset):
    def __init__(self, src_root, tgt_root, transform=None):
        self.src_root = src_root
        self.tgt_root = tgt_root
        self.transform = transform
        self.classes = sorted(os.listdir(src_root))
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        # Index images per class
        self.src_imgs = {cls: [os.path.join(src_root, cls, f)
                               for f in os.listdir(os.path.join(src_root, cls))
                               if f.lower().endswith(IMG_EXTENSIONS)]
                         for cls in self.classes}
        self.tgt_imgs = {cls: [os.path.join(tgt_root, cls, f)
                               for f in os.listdir(os.path.join(tgt_root, cls))
                               if f.lower().endswith(IMG_EXTENSIONS)]
                         for cls in self.classes}

        self.index = [(cls, i) for cls in self.classes for i in range(len(self.src_imgs[cls]))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        cls, i = self.index[idx]

        src_path = self.src_imgs[cls][i]
        src_img = pil_loader(src_path)

        tgt_path = random.choice(self.tgt_imgs[cls])
        tgt_img = pil_loader(tgt_path)

        if self.transform:
            src_img = self.transform(src_img)
            tgt_img = self.transform(tgt_img)

        label = self.class_to_idx[cls]
        return src_img, tgt_img, label

def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add_(-1)


def build_dataset(
    data_path: str, final_reso: int,
    hflip=False, mid_reso=1.125,
    two_crops: bool=True
):
    # build augmentations
    mid_reso = round(mid_reso * final_reso)  # first resize to mid_reso, then crop to final_reso
    train_aug, val_aug = [
        transforms.Resize(mid_reso, interpolation=InterpolationMode.LANCZOS), # transforms.Resize: resize the shorter edge to mid_reso
        transforms.RandomCrop((final_reso, final_reso)),
        transforms.ToTensor(), normalize_01_into_pm1,
    ], [
        transforms.Resize(mid_reso, interpolation=InterpolationMode.LANCZOS), # transforms.Resize: resize the shorter edge to mid_reso
        transforms.CenterCrop((final_reso, final_reso)),
        transforms.ToTensor(), normalize_01_into_pm1,
    ]

    train_aug, val_aug = transforms.Compose(train_aug), transforms.Compose(val_aug)
    src_path = os.path.join(data_path, "train_png")
    tgt_path = os.path.join(data_path, "test_png")
    print(src_path) 
    print(tgt_path)
    print("Getting dataset")
    full_dataset = ClassAlignedPairedDataset(src_root=src_path, tgt_root=tgt_path, transform=train_aug)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    # Limit to ~5 patches each for quick smoke tests
    # train_set = Subset(train_set, list(range(min(5, len(train_set)))))
    # val_set = Subset(val_set, list(range(min(5, len(val_set)))))

    num_classes = len(full_dataset.classes)
    print(f"[Dataset] {len(train_set)=}, {len(val_set)=}, {num_classes=}")
    print(f"[Dataset] {len(train_set)=}, {len(val_set)=}, {num_classes=}")
    return num_classes, train_set, val_set


def pil_loader(path):
    with open(path, 'rb') as f:
        img: PImage.Image = PImage.open(f).convert('RGB')
    return img


def print_aug(transform, label):
    print(f'Transform {label} = ')
    if hasattr(transform, 'transforms'):
        for t in transform.transforms:
            print(t)
    else:
        print(transform)
    print('---------------------------\n')
