# This script turns each leaf photo into 960 numbers using MobileNetV3, a network already trained on ImageNet
# The network was not retrained; it is only used to describe the photos
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models

WEIGHTS = models.MobileNet_V3_Large_Weights.DEFAULT
MODEL = models.mobilenet_v3_large(weights=WEIGHTS)
MODEL.classifier = torch.nn.Identity()   # remove the last layer so that the output is 960 numbers per photo
MODEL.eval()
PREP = WEIGHTS.transforms()              # resizes and scales a photo the way the network expects


def list_images(root):
    # All photos in root/<disease folder>/; the folder name is the label
    paths = sorted(p for p in Path(root).glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    labels = np.array([p.parent.name for p in paths])
    return paths, labels


def embed(paths, gray=False):
    # gray=True makes each photo black and white first (used for the colour test)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):    # 64 photos at a time so memory doesn't run out
            batch = []
            for p in paths[i:i + 64]:
                img = Image.open(p)
                if gray:
                    img = img.convert("L")
                batch.append(PREP(img.convert("RGB")))
            out.append(MODEL(torch.stack(batch)).numpy())
    return np.vstack(out)
