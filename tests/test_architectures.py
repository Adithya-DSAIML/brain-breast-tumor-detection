import torch
from brain_breast_tumor_detection.models.architectures import build_resnet50

def test_resnet50_output_shape():
    model = build_resnet50(num_classes=5)
    samples = torch.randn(2,3,224,224)
    with torch.inference_mode():
        output = model(samples)

    assert output.shape == (2,5)
