from argparse import ArgumentParser
import math
import numpy as np
import torch
import torch.nn.functional as F


def calc_sim(a: torch.Tensor, b: torch.Tensor):
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return torch.mm(a, b.T)


def topk_acc(k, gt_lbls: torch.Tensor, aug_ids: torch.Tensor):
    return (gt_lbls[:, :k] == aug_ids[:, None]).any(-1).float().mean().item()


def eval_test(orig_ids, orig_ftrs, aug_ids, aug_ftrs, ks=None):
    if ks is None:
        ks = (1, 3, 5, 10, 100, 0.0003, 0.001, 0.01)

    accs = {}

    orig_ids = torch.tensor(orig_ids)
    aug_ids = torch.tensor(aug_ids)
    orig_ftrs = torch.tensor(orig_ftrs)
    aug_ftrs = torch.tensor(aug_ftrs)

    # all images per person
    sim = calc_sim(aug_ftrs, orig_ftrs)
    ordering = sim.argsort(descending=True, dim=-1)
    gt_lbls = orig_ids[None].expand(ordering.shape).gather(1, ordering)

    n_people = len(orig_ids.unique())
    for k in ks:
        if isinstance(k, float):
            accs[f"top all   {k*100:.2f}% acc"] = topk_acc(math.floor(k * n_people), gt_lbls, aug_ids)
        else:
            accs[f"top all   {k: <5} acc"] = topk_acc(k, gt_lbls, aug_ids)
    accs["num all  "] = len(orig_ftrs)

    # few (5) images per person
    NUM_FEW = 5
    sub_ids = []
    for i in torch.unique(orig_ids):
        m = orig_ids == i
        sub_ids.append(m.nonzero()[:NUM_FEW, 0])
    sub_ids = torch.cat(sub_ids)
    sim = calc_sim(aug_ftrs, orig_ftrs[sub_ids])
    ordering = sim.argsort(descending=True, dim=-1)
    gt_lbls = orig_ids[sub_ids][None].expand(ordering.shape).gather(1, ordering)

    for k in ks:
        if isinstance(k, float):
            accs[f"top few   {k*100:.2f}% acc"] = topk_acc(math.ceil(k * n_people), gt_lbls, aug_ids)
        else:
            accs[f"top few   {k: <5} acc"] = topk_acc(k, gt_lbls, aug_ids)
    accs["num few  "] = len(sub_ids)

    # one image per person
    first_ids = np.unique(orig_ids, return_index=True)[1]
    sim = calc_sim(aug_ftrs, orig_ftrs[first_ids])
    ordering = sim.argsort(descending=True, dim=-1)
    gt_lbls = orig_ids[first_ids][None].expand(ordering.shape).gather(1, ordering)

    for k in ks:
        if isinstance(k, float):
            accs[f"top first {k*100:.2f}% acc"] = topk_acc(math.ceil(k * n_people), gt_lbls, aug_ids)
        else:
            accs[f"top first {k: <5} acc"] = topk_acc(k, gt_lbls, aug_ids)
    accs["num first"] = len(first_ids)

    return accs


def cli():
    parser = ArgumentParser()
    parser.add_argument("ftrs", help="Path to .npz file, generated with apply.py.")
    parser.add_argument("-k", nargs="+", type=float, default=None)
    args = parser.parse_args()

    ftrs = np.load(args.ftrs)

    accs = eval_test(
        orig_ids=ftrs["orig_ids"],
        orig_ftrs=ftrs["orig_ftrs"],
        aug_ids=ftrs["aug_ids"],
        aug_ftrs=ftrs["aug_ftrs"],
        ks=args.k,
    )
    print("people:", len(ftrs["names"]))
    for k in sorted(accs.keys()):
        print(f"{k}:", accs[k])


if __name__ == "__main__":
    cli()
