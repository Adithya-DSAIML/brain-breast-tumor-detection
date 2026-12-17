from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / 'configs'/ 'model.yaml'
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

with open(CONFIG_PATH, 'r') as file:
    CONFIG = yaml.safe_load(file)


MODEL_CONFIG = CONFIG["model"]
INPUT_CONFIG = CONFIG["input"]


MODEL_NAME = MODEL_CONFIG["name"]
MODEL_VERSION = MODEL_CONFIG["version"]
ARCHITECTURE = MODEL_CONFIG["architecture"]

CHECKPOINT_PATH = ARTIFACTS_DIR / MODEL_CONFIG["checkpoint_file"]

CLASS_NAMES = MODEL_CONFIG["classes"]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_TO_IDX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

IDX_TO_CLASS = {
    index: name
    for name, index in CLASS_TO_IDX.items()
}


IMAGE_SIZE = INPUT_CONFIG["image_size"]
INPUT_CHANNELS = INPUT_CONFIG["channels"]
COLOR_MODE = INPUT_CONFIG["color_mode"]


NORMALIZATION = INPUT_CONFIG["normalization"]

IMAGENET_MEAN = tuple(NORMALIZATION["mean"])
IMAGENET_STD = tuple(NORMALIZATION["std"])