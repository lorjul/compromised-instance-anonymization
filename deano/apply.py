from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser
from mydata import get_single_loader
from mymodel import ContrastiveLearningNet
from eval_test import eval_test


def apply_model(model, device, dataloader):
    ftrs_by_person = defaultdict(list)
    with torch.inference_mode():
        for data in tqdm(dataloader, colour="MAGENTA", desc="🔍 ", leave=False):
            img = data["img"]
            file_name = data["file_name"]

            prediction = model(img.to(device))

            for pred, fn in zip(prediction.cpu().numpy(), file_name):
                person = Path(fn).parent.stem
                ftrs_by_person[person].append(pred)
    return ftrs_by_person


def cli():
    parser = ArgumentParser()
    parser.add_argument("anno", help="Path to annotation JSON")
    parser.add_argument("orig", help="Folder with original images")
    parser.add_argument("aug", help="Folder with augmented images")
    parser.add_argument("model", help="Path to best_state.pth")
    parser.add_argument("--output", default=None, help="Output file for features. Must have .npz extension")
    parser.add_argument("--bs", default=32, type=int, help="Batch size")
    parser.add_argument("--workers", default=10, type=int)
    parser.add_argument("--imsize", required=True, type=int, help="Image size used for training")
    parser.add_argument("--backbone", default="resnet50", help="resnet50, vit, dino, convnext")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ContrastiveLearningNet(backbone=args.backbone)
    checkpoint = torch.load(args.model, weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(device)

    test_orig_loader = get_single_loader(
        path=args.anno,
        split="test",
        orig_root=args.orig,
        img_size=args.imsize,
        batch_size=args.bs,
        num_workers=args.workers,
    )
    orig_dict = apply_model(model, device, test_orig_loader)
    del test_orig_loader

    test_aug_loader = get_single_loader(
        path=args.anno,
        split="test",
        aug_root=args.aug,
        img_size=args.imsize,
        batch_size=args.bs,
        num_workers=args.workers,
    )

    aug_dict = apply_model(model, device, test_aug_loader)

    # merge to one final file
    # only evaluate people that are in aug and orig
    names = sorted(set(aug_dict.keys()).intersection(set(orig_dict.keys())))
    aug_ftrs = []
    orig_ftrs = []
    aug_ids = []
    orig_ids = []
    for i, k in enumerate(names):
        aug_ftrs.append(aug_dict[k])
        orig_ftrs.append(orig_dict[k])
        aug_ids.append(np.full((len(aug_dict[k]),), fill_value=i, dtype=int))
        orig_ids.append(np.full((len(orig_dict[k]),), fill_value=i, dtype=int))
    aug_ftrs = np.concatenate(aug_ftrs)
    aug_ids = np.concatenate(aug_ids)
    orig_ftrs = np.concatenate(orig_ftrs)
    orig_ids = np.concatenate(orig_ids)

    if args.output:
        np.savez(args.output, names=names, aug_ftrs=aug_ftrs, aug_ids=aug_ids, orig_ftrs=orig_ftrs, orig_ids=orig_ids)

    accs = eval_test(orig_ids=orig_ids, orig_ftrs=orig_ftrs, aug_ids=aug_ids, aug_ftrs=aug_ftrs)
    print("people:", len(names))
    for k in sorted(accs.keys()):
        print(f"{k}:", accs[k])


if __name__ == "__main__":
    cli()
