from pathlib import Path

import numpy as np
import pytest

from brain_breast_tumor_detection.config import (
    CHECKPOINT_PATH,
    IDX_TO_CLASS
)

from brain_breast_tumor_detection.predictor.inference import (
    load_resnet50,
    predict_image
)

from brain_breast_tumor_detection.preprocessing.image import preprocess_image


def test_predict_image():

    model = load_resnet50(CHECKPOINT_PATH, device="cpu")

    image = np.zeros((224, 224, 3), dtype=np.uint8)

    image_tensor = preprocess_image(image)

    prediction = predict_image(model, image_tensor)

    assert prediction["predicted_class"] in IDX_TO_CLASS.values()

    assert 0.0 <= prediction["confidence"] <= 1.0

    assert set(prediction["class_probabilities"].keys()) == set(IDX_TO_CLASS.values())

    assert sum(prediction["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-5)