# Brain & Breast Tumor Classification

**ResNet50 · PyTorch · FastAPI · Grad-CAM · Docker**

An end-to-end medical image classification research application for brain and breast images. It combines a trained ResNet50 model, a FastAPI inference service, Grad-CAM visual explanations, and a browser-based interface.

> **Research and educational use only.** This application is not a medical device and is not intended to diagnose, screen for, or guide treatment of any medical condition. Model predictions and Grad-CAM visualizations are not clinically validated findings. Do not use them to make medical decisions.

---

## Overview

ScanInsight lets a user upload a brain or breast image and inspect the output of a five-class image classifier. The application returns the model's predicted class and class scores, together with Grad-CAM visualizations that help illustrate which image regions influenced the selected class score.

The application includes:

- Image upload with drag-and-drop support and a preview.
- Image decoding and preprocessing before inference.
- ResNet50 classification using the trained checkpoint.
- Class score distribution for all five output classes.
- Grad-CAM visualizations in three views: original image, blended overlay, and standalone heatmap.
- Overlay intensity adjustment, image enlargement, and image download.
- FastAPI endpoints for health checks and prediction.
- A Docker image for running the application in a consistent environment.

## Classification classes

The model produces five class outputs, in this order:

1. `No tumor`
2. `Tumor`
3. `benign`
4. `malignant`
5. `normal`

The class order is important: the output index from the model must map to the same class order used when training the checkpoint. The application reads the class names from `configs/model.yaml`.

The labels represent the classes used by the training dataset. They should be interpreted in the context of that dataset and the image type supplied; this project does not provide a clinically validated diagnostic interpretation.

## How it works

```mermaid
flowchart TD
    A["Select image"] --> B["Browser<br/>frontend"]
    B -->|"POST /predict"| C["FastAPI"]
    C --> D["Decode<br/>image"]
    D --> E["Preprocess<br/>image"]
    E --> F["ResNet50<br/>inference"]
    F --> G["Predicted class<br/>and scores"]
    F --> H["Grad-CAM"]
    H --> I["Overlay and<br/>heatmap"]
    G --> J["JSON response"]
    I --> J
    J --> B
    B --> K["Display results<br/>in browser"]
```

### Inference pipeline

1. The browser sends an uploaded image to `POST /predict` as `multipart/form-data`.
2. FastAPI reads and decodes the image using OpenCV.
3. Preprocessing converts the image from OpenCV's BGR channel order to RGB, resizes it to the configured input size, converts it to a floating-point tensor, and applies the configured normalization.
4. ResNet50 produces the five class scores. Softmax is used to produce the displayed class score distribution.
5. Grad-CAM generates a heatmap for the predicted class using the final ResNet50 stage (`model.layer4[-1]`) as its target layer.
6. The API returns the prediction, class scores, a blended overlay, and a standalone heatmap. The frontend displays these results.

Grad-CAM is an approximate model-explanation technique. It highlights regions that influenced a class score; it does **not** outline, segment, or confirm the location of a tumor.

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch |
| Model architecture | ResNet50 from torchvision |
| Image transformations | torchvision transforms v2 |
| Image processing | OpenCV and NumPy |
| Model explanation | `grad-cam` (`pytorch_grad_cam`) |
| API | FastAPI |
| ASGI server | Uvicorn |
| Configuration | YAML and PyYAML |
| Dependency management | uv |
| Frontend | HTML, CSS, JavaScript |
| Containerization | Docker |

## Repository structure

```text
Brain Breast Tumor Detection/
├── artifacts/
│   └── resnet50_best.pth        # supplied separately; not committed
├── configs/
│   └── model.yaml               # model and preprocessing configuration
├── frontend/
│   ├── index.html
│   └── static/
│       ├── styles.css
│       └── app.js
├── notebooks/                   # training and experimentation notebooks
├── scripts/                     # project utility scripts
├── tests/
│   ├── test_architectures.py
│   ├── test_checkpoint.py
│   └── test_preprocessing.py
├── src/
│   └── brain_breast_tumor_detection/
│       ├── __init__.py
│       ├── config.py
│       ├── api/
│       │   ├── __init__.py
│       │   └── main.py
│       ├── models/
│       │   ├── __init__.py
│       │   └── architectures.py
│       ├── predictor/
│       │   ├── __init__.py
│       │   ├── inference.py
│       │   └── gradcam.py
│       ├── preprocessing/
│       │   ├── __init__.py
│       │   └── image.py
│       └── utils/
│           └── __init__.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Configuration and model checkpoint

The application configuration is stored in:

```text
configs/model.yaml
```

It defines the model architecture and checkpoint filename, class ordering, input image size, colour mode, and normalization values. Keep this configuration consistent with the settings used when the model was trained.

The inference service expects the trained checkpoint at:

```text
artifacts/resnet50_best.pth
```

**The checkpoint and dataset are not included in this repository.** Obtain the checkpoint through the project's chosen file-sharing or model-hosting location and place it at the path above before starting the application. No checkpoint download URL is provided in this repository yet.

The checkpoint must match the ResNet50 architecture and classifier head defined by the application. A different checkpoint may fail to load or produce invalid predictions.

## Run locally

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- The trained checkpoint at `artifacts/resnet50_best.pth`

### 1. Clone the repository

```bash
git clone https://github.com/Adithya-DSAIML/brain-breast-tumor-detection.git
cd brain-breast-tumor-detection
```

### 2. Provide the checkpoint

Place the trained model file at:

```text
artifacts/resnet50_best.pth
```

### 3. Install dependencies

```bash
uv sync
```

### 4. Start the application

```bash
uv run uvicorn brain_breast_tumor_detection.api.main:app \
    --reload \
    --host 127.0.0.1 \
    --port 8000
```

Open the frontend at:

```text
http://127.0.0.1:8000/
```

FastAPI's interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The health endpoint is:

```text
http://127.0.0.1:8000/health
```

## Run with Docker

The repository includes a multi-stage Dockerfile. The runtime stage copies the prepared virtual environment, application source, configuration, frontend, and model checkpoint into the final image.

Ensure the checkpoint exists at `artifacts/resnet50_best.pth` before building.

### 1. Build the image

```bash
docker build -t brain-breast-tumor-detection-api:local .
```

### 2. Run the container

```bash
docker run --rm \
    --name brain-breast-tumor-container \
    -p 8000:8000 \
    brain-breast-tumor-detection-api:local
```

### 3. Open the application

- Frontend: <http://localhost:8000/>
- API documentation: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

To stop the running container, press `Ctrl+C` in the terminal where it is running.

## API endpoints

### `GET /health`

Returns the service and model-loading status.

Example response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### `POST /predict`

Accepts an image as `multipart/form-data` using the form field `file`. The application currently accepts JPG, JPEG, and PNG image content and enforces a 15 MB request-file limit.

Example request:

```bash
curl -X POST "http://localhost:8000/predict" \
    -F "file=@sample_image.jpg;type=image/jpeg"
```

The response contains:

| Field | Description |
|---|---|
| `predicted_class` | Name of the highest-scoring class |
| `confidence` | Softmax score for the predicted class |
| `class_probabilities` | Softmax scores for all five classes |
| `gradcam_overlay` | Base64 PNG data URI of the image and heatmap blended together |
| `gradcam_heatmap` | Base64 PNG data URI of the standalone colour heatmap |
| `explanation_note` | Description of the Grad-CAM visualization's limitations |

The JSON response contains Base64 image data URIs. The frontend can display these directly in image elements.

## Testing

Run the test suite from the repository root:

```bash
uv run pytest -v
```

Run individual test modules when needed:

```bash
uv run pytest tests/test_architectures.py -v
uv run pytest tests/test_checkpoint.py -v
uv run pytest tests/test_preprocessing.py -v
```

The current tests cover the model output shape, checkpoint loading, image decoding, preprocessing, and RGB channel conversion.

## Model experiments and evaluation

Three architectures were implemented and compared during experimentation. All models predict the same five classes: `No tumor`, `Tumor`, `benign`, `malignant`, and `normal`.

### Architectures evaluated

| Model | Architecture | Training approach |
|---|---|---|
| **Baseline CNN** | Four convolutional blocks with 32, 64, 128, and 256 channels. Each block uses convolution, batch normalization, ReLU, and max pooling, followed by adaptive average pooling and a dropout/linear classifier. | Custom CNN trained from scratch. |
| **SmallResNet18 CNN** | A lightweight residual network with a 32-channel stem and four residual stages (32, 64, 128, and 256 channels), followed by adaptive average pooling and a dropout/linear classifier. | Custom residual network trained from scratch. |
| **ResNet50** | `torchvision` ResNet50 initialized with ImageNet-pretrained weights. The earlier backbone layers were frozen; `layer4` and the replacement dropout/linear classification head were trained for the five project classes. | Transfer learning / fine-tuning. Approximately 14.97 million of 23.52 million parameters were trainable. |

### Validation methodology

The dataset's official training partition was split into training and validation subsets using a stratified 80/20 split. The resulting validation set contained **455 images**. The official test partition was kept separate and contained **370 images**.

The models were trained using class-weighted cross-entropy loss and AdamW. A `ReduceLROnPlateau` learning-rate scheduler and early stopping (patience of six epochs, based on validation loss) were used. The checkpoint with the **lowest validation loss** was saved and restored before the final validation classification report was generated.

### Validation-set comparison

The following metrics are from the classification reports produced after restoring each model's selected checkpoint. Values are percentages.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 79.34% | 75.21% | 83.72% | 75.83% | 80.57% | 83.72% |
| SmallResNet18 CNN | 90.77% | 85.77% | 91.52% | 86.95% | 91.38% | 91.52% |
| **ResNet50** | **94.51%** | **90.26%** | **92.52%** | **91.29%** | **94.60%** | **92.52%** |

ResNet50 achieved the strongest overall validation results and was selected for the inference application. The custom SmallResNet18 CNN was a substantial improvement over the baseline CNN while remaining a smaller, custom architecture.

**Checkpoint-selection note:** The comparison above reports metrics for the checkpoint selected by minimum validation loss, not the highest validation accuracy observed at any individual epoch. ResNet50 reached 96.70% validation accuracy in its epoch-by-epoch training log, but the checkpoint selected by the training procedure was the one with the lowest validation loss. Its post-restoration validation classification report—the result shown in the table—records 94.51% accuracy.

### ResNet50 performance on the held-out test set

The selected ResNet50 checkpoint was evaluated once on the separate official test partition, containing **370 images**.

| Metric | Test result |
|---|---:|
| Accuracy | **91.62%** |
| Macro precision | 90.00% |
| Macro recall | 90.00% |
| Macro F1-score | **89.42%** |
| Weighted precision | 93.00% |
| Weighted recall | 92.00% |
| Weighted F1-score | 92.00% |

#### Class-wise test results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No tumor | 100.00% | 96.00% | 98.00% | 100 |
| Tumor | 96.00% | 100.00% | 98.00% | 100 |
| benign | 98.00% | 76.00% | 86.00% | 80 |
| malignant | 74.00% | 95.00% | 83.00% | 60 |
| normal | 81.00% | 83.00% | 82.00% | 30 |

The test accuracy is 91.62% (shown as 92% when rounded in the classification report), and the macro F1-score is 89.42%. The class-wise results show that performance is not uniform across classes: for example, recall is lower for `benign` (76.00%), while precision is lower for `malignant` (74.00%). These results should therefore be read together with the per-class support and metrics, rather than relying on accuracy alone.

The notebook reports a held-out test evaluation for ResNet50 only. Test-set metrics for the Baseline CNN and SmallResNet18 CNN are not reported, so they are not included in this comparison.

## Limitations

- The application predicts only the five classes defined by the training configuration.
- The class labels span brain and breast image categories. The prediction should be interpreted in the context of the dataset and image type used for training.
- Model performance on data from other institutions, scanners, acquisition protocols, or populations has not been established by this application alone.
- Softmax scores are not necessarily calibrated probabilities and should not be interpreted as diagnostic certainty.
- Grad-CAM is a coarse model explanation. It does not produce a tumor segmentation mask or verify the location of a tumor.
- The application has not been validated for clinical use.

## Privacy and responsible use

Do not commit datasets, patient images, medical records, or other sensitive information to this repository. Use non-identifiable sample images for demonstrations. Before making the application accessible to other users, review authentication, access control, upload handling, logging, retention, and hosting security. Do not use real patient information in a public demonstration without the required authorization and safeguards.

## Deployment status

The application has been containerized with Docker and tested locally. Cloud deployment is a separate step and is not represented as completed in this repository. Deployment configuration and public service URLs should be added only after a cloud deployment has been completed and tested.

## Acknowledgements

This project uses open-source tools and libraries, including PyTorch, torchvision, FastAPI, OpenCV, `grad-cam`, Docker, and uv.

---

**Disclaimer:** This project is intended for educational and research purposes only. It is not a medical device, does not provide medical advice, and must not be used for clinical diagnosis or treatment decisions.