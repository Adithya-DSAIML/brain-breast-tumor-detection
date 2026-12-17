
import base64

import cv2
import numpy as np
import torch

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def generate_gradcam(model, image_tensor, original_image):

    device = next(model.parameters()).device

    image = image_tensor.unsqueeze(0).to(device)

    model.eval()

    with torch.inference_mode():

        logits = model(image)
        probabilities = logits.softmax(dim=1)[0]
        predicted_class = logits.argmax(dim=1).item()

    target_layer = model.layer4[-1]

    with GradCAM(
        model=model,
        target_layers=[target_layer]
    ) as cam:

        heatmap = cam(
            input_tensor=image,
            targets=[ClassifierOutputTarget(predicted_class)]
        )[0]

    original = np.float32(original_image) / 255.0

    height, width = original.shape[:2]

    heatmap = cv2.resize(
        heatmap,
        (width, height)
    )

    overlay = show_cam_on_image(
        original,
        heatmap,
        use_rgb=False
    )

    colored_heatmap = cv2.applyColorMap(
        np.uint8(255 * np.clip(heatmap, 0, 1)),
        cv2.COLORMAP_JET
    )

    overlay_success, overlay_encoded = cv2.imencode(
        ".png",
        overlay
    )

    heatmap_success, heatmap_encoded = cv2.imencode(
        ".png",
        colored_heatmap
    )

    if not overlay_success or not heatmap_success:
        raise RuntimeError("Could not encode Grad-CAM images.")

    overlay_base64 = base64.b64encode(
        overlay_encoded.tobytes()
    ).decode("utf-8")

    heatmap_base64 = base64.b64encode(
        heatmap_encoded.tobytes()
    ).decode("utf-8")

    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities.cpu().tolist(),
        "gradcam_overlay": f"data:image/png;base64,{overlay_base64}",
        "gradcam_heatmap": f"data:image/png;base64,{heatmap_base64}"
    }
