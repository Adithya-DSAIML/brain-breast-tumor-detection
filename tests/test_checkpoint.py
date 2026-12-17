from pathlib import Path
from brain_breast_tumor_detection.predictor.inference import load_resnet50

def test_resnet_checkpoint_loading():
    checkpoint_path = Path("artifacts/resnet50_best.pth")

    model = load_resnet50(checkpoint_path)

    assert model is not None