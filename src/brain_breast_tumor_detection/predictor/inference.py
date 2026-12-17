from pathlib import Path
import torch
import torch.nn as nn

from brain_breast_tumor_detection.models.architectures import build_resnet50
from brain_breast_tumor_detection.config import NUM_CLASSES, IDX_TO_CLASS

def load_resnet50(
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu"
        ) -> nn.Module:

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_resnet50(num_classes=5)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model
    
def predict_image(model: nn.Module, image_tensor: torch.tensor) -> dict:
    device = next(model.parameters()).device
    image_tensor = image_tensor.unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=-1)[0]
        predicted_idx = torch.argmax(logits, dim=-1).item()

    class_probabilities = {
        IDX_TO_CLASS[idx] : float(probabilities[idx].item())
        for idx in range(len(IDX_TO_CLASS))
    }

    return {
        'predicted_class' : IDX_TO_CLASS[predicted_idx],
        'confidence' : class_probabilities[IDX_TO_CLASS[predicted_idx]],
        "class_probabilities" : class_probabilities
    }