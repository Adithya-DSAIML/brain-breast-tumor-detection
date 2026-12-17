import cv2
import numpy as np
import pytest
import torch

from brain_breast_tumor_detection.preprocessing.image import (
    decode_image,
    preprocess_image
)


def test_decode_image():

    image = np.zeros((300, 400, 3), dtype=np.uint8)
    image[:, :, 2] = 255

    success, encoded_image = cv2.imencode(".png", image)

    assert success

    decoded_image = decode_image(encoded_image.tobytes())

    assert isinstance(decoded_image, np.ndarray)
    assert decoded_image.shape == (300, 400, 3)


def test_preprocess_image():

    image = np.zeros((300, 400, 3), dtype=np.uint8)

    image_tensor = preprocess_image(image)

    assert image_tensor.shape == (3, 224, 224)
    assert image_tensor.dtype == torch.float32
    assert torch.isfinite(image_tensor).all()


def test_preprocess_rgb_conversion():

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:, :, 2] = 255

    image_tensor = preprocess_image(image)

    pixel = image_tensor[:, 50, 50]

    expected = torch.tensor([
        (1.0 - 0.485) / 0.229,
        (0.0 - 0.456) / 0.224,
        (0.0 - 0.406) / 0.225
    ])

    assert torch.allclose(pixel, expected, atol=1e-5)


def test_decode_invalid_image():
    assert decode_image(b"invalid image data") is None


def test_decode_empty_image():
    assert decode_image(b"") is None