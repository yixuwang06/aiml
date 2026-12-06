"""Four-way hand-crop classifier trained for the coursework."""
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from model import Backbone, ResidualBlock


CLASSES = ["palm", "fist", "like", "other"]
CONTEXT = 1.35
PAD_RGB = (128, 128, 128)


def square_crop(image, box, size, context=CONTEXT):
    """Square in source-image pixels around normalized xyxy, with gray out-of-frame pixels."""
    width, height = image.size
    x1, y1, x2, y2 = box
    side = max((x2-x1)*width, (y2-y1)*height, 1.) * context
    left = (x1+x2)*width/2 - side/2
    top = (y1+y2)*height/2 - side/2
    return image.transform((size, size), Image.Transform.AFFINE,
                           (side/size, 0., left, 0., side/size, top),
                           resample=Image.Resampling.BILINEAR, fillcolor=PAD_RGB)


class ROIClassifier(Backbone):
    def __init__(self):
        super().__init__()
        self.layer4 = nn.Sequential(ResidualBlock(256, 512, 2), ResidualBlock(512, 512, 1))
        self.fc = nn.Linear(512, len(CLASSES))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, image):
        _, coarse = super().forward((image - self.mean) / self.std)
        features = F.adaptive_avg_pool2d(self.layer4(coarse), 1).flatten(1)
        return self.fc(features)
