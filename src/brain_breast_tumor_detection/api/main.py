
from contextlib import asynccontextmanager
from pathlib import Path

import torch

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from brain_breast_tumor_detection.config import (
    CHECKPOINT_PATH,
    IDX_TO_CLASS
)

from brain_breast_tumor_detection.predictor.inference import load_resnet50

from brain_breast_tumor_detection.predictor.gradcam import generate_gradcam

from brain_breast_tumor_detection.preprocessing.image import (
    decode_image,
    preprocess_image
)


MAX_UPLOAD_SIZE = 15 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    app.state.model = load_resnet50(
        CHECKPOINT_PATH,
        device
    )

    yield

    app.state.model = None


app = FastAPI(
    title="Brain Breast Tumor Detection API",
    description="Medical image classification research application with Grad-CAM visualization.",
    version="1.0.0",
    lifespan=lifespan
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FRONTEND_DIR = PROJECT_ROOT / "frontend"


app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR / "static"),
    name="static"
)


@app.get("/", include_in_schema=False)
async def frontend():

    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
async def health():

    return {
        "status": "ok",
        "model_loaded": app.state.model is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(image_bytes) > MAX_UPLOAD_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 15 MB upload limit."
        )

    image = decode_image(image_bytes)

    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image file."
        )

    image_tensor = preprocess_image(image)

    result = generate_gradcam(
        app.state.model,
        image_tensor,
        image
    )

    probabilities = result["probabilities"]

    predicted_idx = result["predicted_class"]

    class_probabilities = {
        IDX_TO_CLASS[idx]: float(probability)
        for idx, probability in enumerate(probabilities)
    }

    return {
        "predicted_class": IDX_TO_CLASS[predicted_idx],
        "confidence": float(probabilities[predicted_idx]),
        "class_probabilities": class_probabilities,
        "gradcam_overlay": result["gradcam_overlay"],
        "gradcam_heatmap": result["gradcam_heatmap"],
        "explanation_note": (
            "Grad-CAM highlights image regions that influenced "
            "the model's selected prediction. It does not identify "
            "or segment the actual tumor."
        )
    }
