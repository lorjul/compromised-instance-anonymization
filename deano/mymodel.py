import torch
import torchvision
from torch import nn
from torchvision import models
from torchvision.models import ConvNeXt_Tiny_Weights, ViT_B_16_Weights


class ClassificationTransferLearningNet(torch.nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.model = models.resnet18(weights="DEFAULT")
        self.classifier = nn.Linear(1000, num_classes)

    def forward(self, x: torch.Tensor):
        x = self.model(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class ContrastiveLearningNet(torch.nn.Module):
    def __init__(self, backbone="resnet50"):
        super().__init__()
        if backbone == "resnet50":
            model = models.resnet50(weights="DEFAULT")
            self.backbone = nn.Sequential(*list(model.children())[:-1])
            hidden_dim = model.fc.in_features
        elif backbone == "vit":
            self.backbone = torchvision.models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            hidden_dim = self.backbone.hidden_dim
            self.backbone.heads = nn.Identity()
        elif backbone == "dino":
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            #self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
            hidden_dim = self.backbone.embed_dim
        elif backbone == "convnext":
            self.backbone = torchvision.models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
            self.backbone.classifier = nn.Identity()
            hidden_dim = 768
        else:
            raise ValueError(f"Backbone {backbone} not supported. Possible values: resnet50, vit, dino, convnext")

        layers = list()
        layers.append((hidden_dim, hidden_dim, nn.BatchNorm1d(hidden_dim), nn.ReLU()))
        layers.append((hidden_dim, hidden_dim, nn.BatchNorm1d(hidden_dim), nn.ReLU()))
        layers.append((hidden_dim, hidden_dim, nn.BatchNorm1d(hidden_dim), nn.ReLU()))
        layers.append((hidden_dim, hidden_dim, nn.BatchNorm1d(hidden_dim), None))

        feature_layers = list()
        for block in layers:
            input_dim, output_dim, batch_norm, non_linerarity = block
            feature_layers.append(nn.Linear(input_dim, output_dim))

            if batch_norm:
                feature_layers.append(batch_norm)

            if non_linerarity:
                feature_layers.append(non_linerarity)

        self.feature_layers = nn.Sequential(*feature_layers)

    def forward(self, x: torch.Tensor):
        backbone_output = self.backbone(x).flatten(start_dim=1)
        output = self.feature_layers(backbone_output)
        return output


class ContrastiveCrossEntropyLoss(torch.nn.Module):
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction='mean')
        if temperature < 1e-8:
            exit("Temperature of ContrastiveEntropyLoss too small")

    def forward(self, prediction_images: torch.Tensor, prediction_images_contrastive: torch.Tensor):
        batch_size = prediction_images.shape[0]

        prediction_images = nn.functional.normalize(prediction_images, dim=1)
        prediction_images_contrastive = nn.functional.normalize(prediction_images_contrastive, dim=1)

        # inverted identity matrix to filter all comparisons of pictures with itself
        identity_matrix = ~torch.eye(batch_size, device=prediction_images.device, dtype=torch.bool)

        logits_00 = torch.einsum("nc,mc->nm", prediction_images, prediction_images) / self.temperature
        logits_01 = torch.einsum("nc,mc->nm", prediction_images, prediction_images_contrastive) / self.temperature
        logits_10 = torch.einsum("nc,mc->nm", prediction_images_contrastive, prediction_images) / self.temperature
        logits_11 = torch.einsum("nc,mc->nm", prediction_images_contrastive, prediction_images_contrastive) / self.temperature

        logits_00 = logits_00[identity_matrix].view(batch_size, -1)
        logits_11 = logits_11[identity_matrix].view(batch_size, -1)

        logits_0100 = torch.cat([logits_01, logits_00], dim=1)
        logits_1011 = torch.cat([logits_10, logits_11], dim=1)

        logits = torch.cat([logits_0100, logits_1011], dim=0)

        labels = torch.arange(batch_size, device=prediction_images.device, dtype=torch.long)
        labels = labels.repeat(2)

        loss = self.cross_entropy_loss(logits, labels)

        return loss


