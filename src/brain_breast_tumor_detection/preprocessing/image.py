import numpy as np
import torch
import cv2

from torchvision.transforms import v2
from brain_breast_tumor_detection.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

eval_transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((IMAGE_SIZE, IMAGE_SIZE),antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

def decode_image(image_bytes: bytes) -> np.ndarray | None:

    if not image_bytes:
        return None

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    return image


def preprocess_image(image: np.ndarray) -> torch.Tensor:

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_tensor = eval_transform(image)

    return image_tensor