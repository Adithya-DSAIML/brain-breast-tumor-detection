import torch.nn as nn
from torchvision.models import resnet50

def build_resnet50(num_classes: int = 5) -> nn.Module:
    model = resnet50(weights = None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, num_classes)
    )
    return model