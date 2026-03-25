import json
import torch
from pathlib import Path
from datetime import datetime
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from argparse import ArgumentParser
from tqdm import tqdm, trange

from mymodel import ContrastiveLearningNet, ContrastiveCrossEntropyLoss
from mydata import get_loader


class Trainer:
    def evaluate_model(self, dataloader: torch.utils.data.DataLoader):
        self.model.eval()

        pictures_seen = 0
        top1 = 0
        top3 = 0
        with torch.no_grad():
            for data in tqdm(dataloader, colour="GREEN", desc="🎯 ", leave=False):
                images = data["orig"]
                images_contrastive = data["aug"]

                images = images.squeeze()
                images_contrastive = images_contrastive.squeeze()

                images = images.to(self.device)
                images_contrastive = images_contrastive.to(self.device)

                prediction = self.model(images)
                prediction_contrastive = self.model(images_contrastive)

                prediction = nn.functional.normalize(prediction, dim=1)
                prediction_contrastive = nn.functional.normalize(prediction_contrastive, dim=1)

                # comparison = nn.functional.cosine_similarity(prediction, prediction_contrastive, dim=1)
                comparison = torch.mm(prediction, prediction_contrastive.T)

                same_person = torch.eye(len(comparison))

                comparsion_argsort = comparison.argsort(descending=True, dim=-1).cpu()

                sorted_labels = same_person.gather(dim=1, index=comparsion_argsort)
                top1 += int(sorted_labels[:, 0].sum())
                top3 += int(sorted_labels[:, :3].sum())

                pictures_seen += len(images)

        metrics = {
            "acc_top1": top1 / pictures_seen,
            "acc_top3": top3 / pictures_seen,
        }

        return metrics

    def train_one_epoch(self):
        running_train_loss = 0
        train_loss_counter = 0
        self.model.train()
        for data in tqdm(self.train_loader, colour="YELLOW", desc="🏋️ ", unit="batch", leave=False):
            images = data["orig"]
            images_contrastive = data["aug"]

            images = images.to(self.device)
            images_contrastive = images_contrastive.to(self.device)

            self.optimizer.zero_grad()

            prediction_images = self.model(images)
            prediction_images_contrastive = self.model(images_contrastive)

            prediction_images_contrastive = prediction_images_contrastive
            loss = self.criterion(prediction_images, prediction_images_contrastive)
            running_train_loss += loss.detach().cpu().item()
            train_loss_counter += len(images)
            loss.backward()
            self.optimizer.step()

        self.scheduler.step()

        return running_train_loss / train_loss_counter

    def __init__(
        self,
        anno_path: str,
        orig_root: str,
        aug_root: str,
        out_dir: str,
        num_workers: int,
        config: dict,
        merge_valtest: bool = False,
        backbone: str = "resnet50",
    ):
        learn_rate = config["lr"]
        weight_decay = config["weight_decay"]
        sched_gamma = config["sched_gamma"]
        sched_stepsize = config["sched_stepsize"]
        image_size = config["image_size"]
        batch_size = config["batch_size"]

        self.critical_metric = "acc_top1"

        self.out_dir = Path(out_dir)

        self.tensorboard = SummaryWriter(self.out_dir)

        with open(self.out_dir / "config.json", "w") as f:
            to_write = dict(config)
            to_write["aug_root"] = aug_root
            to_write["orig_root"] = orig_root
            to_write["anno_path"] = anno_path
            json.dump(to_write, f)

        self.model = ContrastiveLearningNet(backbone=backbone)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.criterion = ContrastiveCrossEntropyLoss(temperature=config["temperature"])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learn_rate, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=sched_stepsize, gamma=sched_gamma)

        if config["train_edges"]:
            train_loader_kind = "double"
        else:
            train_loader_kind = "orig_aug"

        self.train_loader = get_loader(
            anno_path,
            orig_root=orig_root,
            aug_root=aug_root,
            split="train",
            num_workers=num_workers,
            batch_size=batch_size,
            img_size=image_size,
            kind=train_loader_kind,
        )
        self.val_loader = get_loader(
            anno_path,
            orig_root=orig_root,
            aug_root=aug_root,
            split="valtest" if merge_valtest else "val",
            num_workers=num_workers,
            batch_size=batch_size,
            img_size=image_size,
            kind="orig_aug",
        )

        print("people in train:", len(self.train_loader.dataset))
        print("people in val:", len(self.val_loader.dataset))

    def state_dict(self, epoch: int):
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optim": self.optimizer.state_dict(),
            "sched": self.scheduler.state_dict(),
        }

    def run(self, num_epochs: int, eval_after: int):
        best_metrics = self.evaluate_model(dataloader=self.val_loader)

        for k, v in best_metrics.items():
            self.tensorboard.add_scalar(f"{k}/val", v, global_step=-1)

        best_state = None
        best_state = self.state_dict(epoch=-1)

        for epoch in trange(num_epochs, unit="epoch", desc="🧠 ", colour="CYAN"):
            loss_train = self.train_one_epoch()
            self.tensorboard.add_scalar("loss/train", loss_train, epoch)

            # evaluate on val?
            if (epoch + 1) % eval_after == 0:
                val_metrics = self.evaluate_model(dataloader=self.val_loader)
                for k, v in val_metrics.items():
                    self.tensorboard.add_scalar(f"{k}/val", v, global_step=epoch)

                val_metrics["epoch"] = epoch

                last_state = self.state_dict(epoch)

                with open(self.out_dir / "last_metrics.json", "w") as f:
                    json.dump(val_metrics, f)
                torch.save(last_state, self.out_dir / "last_state.pth")

                if val_metrics["acc_top1"] > best_metrics["acc_top1"]:
                    best_metrics = val_metrics
                    best_state = last_state

                    with open(self.out_dir / "best_metrics.json", "w") as f:
                        json.dump(best_metrics, f)
                    torch.save(best_state, self.out_dir / "best_state.pth")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("anno")
    parser.add_argument("orig")
    parser.add_argument("aug")
    parser.add_argument("output")
    parser.add_argument("--bs", default=32, type=int, help="Batch size")
    parser.add_argument("--epochs", default=150, type=int)
    parser.add_argument("--workers", default=10, type=int)
    parser.add_argument("--imsize", default=384, type=int, help="Image size")
    parser.add_argument("--eval", default=10, type=int, help="Sets after how many epochs the model should be evaluated")
    parser.add_argument("--lr", default=6e-3, type=float, help="Learning rate")
    parser.add_argument("--temp", default=0.5, type=float, help="Temperature for loss")
    parser.add_argument("--wd", default=5e-4, type=float, help="Weight decay for optimizer")
    parser.add_argument("--edges", default=False, action="store_true", help="Whether to train on edge images")
    parser.add_argument("--merge-valtest", default=False, action="store_true")
    parser.add_argument("--backbone", default="resnet50", help="resnet50, vit, dino, convnext")
    args = parser.parse_args()

    sched_gamma = 0.5
    sched_stepsize = 100
    config = {
        "lr": args.lr,
        "weight_decay": args.wd,
        "temperature": args.temp,
        "sched_gamma": sched_gamma,
        "sched_stepsize": sched_stepsize,
        "image_size": args.imsize,
        "batch_size": args.bs,
        "train_edges": args.edges,
    }

    out_dir = Path(args.output)
    timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
    out_dir = out_dir.with_name(out_dir.name + "-" + timestamp)

    print("🤮 Output:", out_dir)

    trainer = Trainer(
        anno_path=args.anno,
        orig_root=args.orig,
        aug_root=args.aug,
        out_dir=out_dir,
        num_workers=args.workers,
        config=config,
        merge_valtest=args.merge_valtest,
        backbone=args.backbone
    )
    trainer.run(num_epochs=args.epochs, eval_after=args.eval)
