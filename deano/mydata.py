from typing import Literal
from pathlib import Path
import json
import random
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as ttfm
from PIL import Image


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SingleImageDataset(Dataset):
    def __init__(self, people_list, orig_root=None, aug_root=None, img_size: int = 448):
        assert (orig_root is None) != (aug_root is None)
        self.imgs = []
        key = "orig" if orig_root is not None else "aug"
        self.root_dir = Path(orig_root if orig_root is not None else aug_root)
        for x in people_list:
            for p in x[key]:
                self.imgs.append({"person": x["person"], "path": p})

        self.transforms = ttfm.Compose(
            [
                ttfm.ToTensor(),
                ttfm.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ttfm.Resize((img_size, img_size)),
            ]
        )

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        x = self.imgs[idx]

        img = self.transforms(Image.open(self.root_dir / x["path"]).convert("RGB"))

        return {
            "person": x["person"],
            "file_name": x["path"],
            "img": img,
        }


class DoubleOrigDataset(Dataset):
    def __init__(self, people_list, orig_root, img_size: int = 448):
        # filter people that only have one image
        self.people = [p for p in people_list if len(p["orig"]) > 1]
        self.orig_root = Path(orig_root)

        self.transforms = ttfm.Compose(
            [
                ttfm.ToTensor(),
                ttfm.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ttfm.Resize((img_size, img_size)),
            ]
        )

    def __len__(self):
        return len(self.people)

    def __getitem__(self, idx):
        person = self.people[idx]
        orig1 = random.choice(person["orig"])
        orig_ok = [p for p in person["orig"] if p != orig1]
        assert len(orig_ok) > 0
        orig2 = random.choice(orig_ok)

        orig1 = self.transforms(Image.open(self.orig_root / orig1).convert("RGB"))
        orig2 = self.transforms(Image.open(self.orig_root / orig2).convert("RGB"))

        return {
            "person": int(person["person"]),
            "orig": orig1,
            "aug": orig2,
        }


class PeopleDataset(Dataset):
    def __init__(self, people_list, orig_root, aug_root, img_size: int = 448):
        # filter people that only have one image
        self.people = [p for p in people_list if len(p["orig"]) > 1]
        self.orig_root = Path(orig_root)
        self.aug_root = Path(aug_root)

        self.transforms = ttfm.Compose(
            [
                ttfm.ToTensor(),
                ttfm.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ttfm.Resize((img_size, img_size)),
            ]
        )

    def __len__(self):
        return len(self.people)

    def __getitem__(self, idx):
        person = self.people[idx]
        # choose a random original and a random augmented
        # make sure that the original image is not the source of the augmented image
        aug = random.choice(person["aug"])
        # aug can be for example: '21/02442/08_059541_aug_0_PnFVoNSi.jpg'
        stem_parts = aug.split("_")
        stem = "_".join(stem_parts[:2])
        orig_ok = [p for p in person["orig"] if not p.startswith(stem)]
        assert len(orig_ok) > 0
        # there should always be one original image that is removed (the source of aug)
        # assert len(orig_ok) == len(person["orig"]) - 1
        orig = random.choice(orig_ok)

        aug = self.transforms(Image.open(self.aug_root / aug).convert("RGB"))
        orig = self.transforms(Image.open(self.orig_root / orig).convert("RGB"))

        return {
            "person": int(person["person"]),
            "aug": aug,
            "orig": orig,
        }


def get_loader(
    path,
    orig_root,
    aug_root,
    split,
    img_size=448,
    batch_size=2,
    num_workers=0,
    kind: Literal["orig_aug", "double"] = "orig_aug",
):
    with open(path) as f:
        data = json.load(f)

    if split == "valtest":
        people = data["val"] + data["test"]
    else:
        people = data[split]

    if kind == "orig_aug":
        dataset = PeopleDataset(people_list=people, orig_root=orig_root, aug_root=aug_root, img_size=img_size)
    elif kind == "double":
        dataset = DoubleOrigDataset(people_list=people, orig_root=orig_root, img_size=img_size)
    else:
        raise ValueError(kind)

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=split == "train",
        drop_last=split != "train",
    )


def get_single_loader(path, split, orig_root=None, aug_root=None, img_size=448, batch_size=2, num_workers=0):
    with open(path) as f:
        people = json.load(f)[split]

    dataset = SingleImageDataset(people_list=people, orig_root=orig_root, aug_root=aug_root, img_size=img_size)

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=split == "train",
        drop_last=split != "train",
    )
