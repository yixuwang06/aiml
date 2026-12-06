"""Training views for a class-agnostic hand locator."""
import random

import numpy as np
from PIL import Image, ImageEnhance


def closeup_view(image, boxes):
    """Crop around one labelled hand and transform every visible box."""
    width, height = image.size
    scale = np.array([width, height, width, height], dtype=np.float32)
    pixels = boxes * scale
    target = random.choice(pixels)
    span = max(target[2] - target[0], target[3] - target[1])
    side = max(12., span / random.uniform(.23, .74))
    aspect = random.uniform(.85, 1.5)
    cw, ch = min(width, max(12, round(side * aspect))), min(height, max(12, round(side)))
    cx = (target[0] + target[2]) / 2 + random.uniform(-.14, .14) * cw
    cy = (target[1] + target[3]) / 2 + random.uniform(-.14, .14) * ch
    x, y = round(np.clip(cx - cw/2, 0, width-cw)), round(np.clip(cy - ch/2, 0, height-ch))
    scaled = (pixels - np.array([x,y,x,y], dtype=np.float32)) / np.array([cw,ch,cw,ch], dtype=np.float32)
    clipped = scaled.clip(0,1)
    centers = .5 * (scaled[:,:2] + scaled[:,2:])
    visible = ((centers >= 0) & (centers <= 1)).all(axis=1)
    visible &= ((clipped[:,2:] - clipped[:,:2]) > .02).all(axis=1)
    return image.crop((x,y,x+cw,y+ch)), clipped[visible]


def locator_view(image, boxes, size):
    if len(boxes) and random.random() < .55:
        image, boxes = closeup_view(image, boxes)
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    if random.random() < .45:
        gamma = random.uniform(.75, 2.15)
        lut = [round(255 * (i / 255) ** gamma) for i in range(256)]
        image = image.point(lut * 3)
        image = ImageEnhance.Contrast(image).enhance(random.uniform(.8,1.3))
    return image, boxes
