"""Center-point gesture detector. Architecture background: Zhou et al., Objects as Points."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.downsample = nn.Identity() if incoming == outgoing else nn.Sequential(
            nn.Conv2d(incoming, outgoing, 1, stride, bias=False), nn.BatchNorm2d(outgoing)
        )

    def forward(self, x):
        hidden = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(hidden)) + self.downsample(x))


class Backbone(nn.Module):
    """The stem and first three stages of the ImageNet ResNet-18 architecture."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(ResidualBlock(64, 64, 1), ResidualBlock(64, 64, 1))
        self.layer2 = nn.Sequential(ResidualBlock(64, 128, 2), ResidualBlock(128, 128, 1))
        self.layer3 = nn.Sequential(ResidualBlock(128, 256, 2), ResidualBlock(256, 256, 1))

    def forward(self, x):
        stem = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        fine = self.layer2(self.layer1(stem))
        return fine, self.layer3(fine)


def conv_norm(incoming, outgoing, kernel):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
    )


class GestureDetector(nn.Module):
    architecture = "resnet18_center_s8s16"

    def __init__(self, num_classes, fusion="sum"):
        super().__init__()
        if fusion not in ("sum", "gated"):
            raise ValueError(f"Unknown feature fusion: {fusion}")
        self.fusion = fusion
        self.backbone = Backbone()
        self.lateral = conv_norm(128, 64, 1)
        self.context = conv_norm(256, 64, 1)
        self.fuse = conv_norm(64, 64, 3)
        self.heat = nn.Sequential(conv_norm(64, 64, 3), nn.Conv2d(64, num_classes, 1))
        self.box = nn.Sequential(conv_norm(64, 64, 3), nn.Conv2d(64, 4, 1))
        nn.init.constant_(self.heat[-1].bias, -3.0)
        nn.init.normal_(self.box[-1].weight, std=0.001)
        with torch.no_grad():
            self.box[-1].bias.copy_(torch.tensor([0., 0., math.log(0.2), math.log(0.2)]))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.gate = None
        if fusion == "gated":
            self.gate = nn.Conv2d(128, 1, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        architecture = checkpoint.get("architecture", cls.architecture)
        if architecture != cls.architecture:
            raise ValueError(f"Unsupported architecture: {architecture}")
        model = cls(len(checkpoint["classes"]), fusion=checkpoint.get("fusion", "sum"))
        model.load_state_dict(checkpoint["model"])
        return model

    def forward(self, image):
        fine, coarse = self.backbone((image - self.mean) / self.std)
        expanded = F.interpolate(self.context(coarse), size=fine.shape[-2:], mode="nearest")
        fine = self.lateral(fine)
        if self.gate is None:
            fused = fine + expanded
        else:
            coarse_weight = 2 * self.gate(torch.cat((fine, expanded), dim=1)).sigmoid()
            fused = (2 - coarse_weight) * fine + coarse_weight * expanded
        features = self.fuse(fused)
        return self.heat(features), self.box(features)


class DeploymentModel(nn.Module):
    """Return 50 class-specific center peaks as normalized xyxy, confidence, class ID."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, image):
        heat, geometry = self.detector(image)
        heat = heat.float().sigmoid()
        peaks = heat * (heat == F.max_pool2d(heat, 3, 1, 1))
        batch, _, height, width = peaks.shape
        scores, indices = peaks.reshape(batch, -1).topk(50, dim=1)
        plane = height * width
        classes = torch.div(indices, plane, rounding_mode="floor")
        cells = indices.remainder(plane)
        geometry = geometry.float().flatten(2).gather(2, cells[:, None].expand(-1, 4, -1))
        center_x = (cells.remainder(width) + geometry[:, 0].sigmoid()) / width
        center_y = (torch.div(cells, width, rounding_mode="floor") + geometry[:, 1].sigmoid()) / height
        half_width = geometry[:, 2].clamp(-7, 1).exp() * 0.5
        half_height = geometry[:, 3].clamp(-7, 1).exp() * 0.5
        return torch.stack([
            (center_x - half_width).clamp(0, 1), (center_y - half_height).clamp(0, 1),
            (center_x + half_width).clamp(0, 1), (center_y + half_height).clamp(0, 1),
            scores, classes.float(),
        ], dim=2)
