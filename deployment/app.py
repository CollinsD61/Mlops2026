from __future__ import annotations

from io import BytesIO
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from src.model import PneumoniaModel
from src.utils import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Pneumonia API")

# Load configuration
config = load_config("config/config.yaml")

# Check if ONNX model is available
onnx_path = Path(config["model_dir"]) / config["onnx_model_name"]
pytorch_path = Path(config["model_dir"]) / config["model_name"]

onnx_session = None
pytorch_model = None

if onnx_path.exists():
    try:
        import onnxruntime as ort
        logger.info(f"Loading ONNX model from {onnx_path}...")
        onnx_session = ort.InferenceSession(str(onnx_path))
        logger.info("ONNX model loaded successfully! Serving requests using ONNX Runtime.")
    except Exception as e:
        logger.error(f"Error loading ONNX model from {onnx_path}: {e}. Falling back to PyTorch.")

if onnx_session is None:
    # Initialize and load PyTorch model weights
    logger.info("Serving requests using PyTorch.")
    pytorch_model = PneumoniaModel(num_classes=config["num_classes"])
    if pytorch_path.exists():
        try:
            pytorch_model.load_state_dict(torch.load(pytorch_path, map_location="cpu"))
            logger.info(f"Successfully loaded trained PyTorch weights from {pytorch_path}")
        except Exception as e:
            logger.error(f"Error loading PyTorch weights from {pytorch_path}: {e}")
    else:
        logger.warning(f"PyTorch weights not found at {pytorch_path}. Running with randomly initialized weights!")
    pytorch_model.eval()

preprocess = transforms.Compose(
    [
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.ToTensor(),
    ]
)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    image = Image.open(BytesIO(content)).convert("RGB")
    tensor = preprocess(image).unsqueeze(0)

    if onnx_session is not None:
        # ONNX inference (highly optimized, no PyTorch execution overhead)
        numpy_input = tensor.numpy()
        input_name = onnx_session.get_inputs()[0].name
        logits = onnx_session.run(None, {input_name: numpy_input})[0]
        pred = int(np.argmax(logits, axis=1)[0])
        mode = "ONNX"
    else:
        # PyTorch fallback inference
        with torch.no_grad():
            logits = pytorch_model(tensor)
            pred = int(torch.argmax(logits, dim=1).item())
        mode = "PyTorch"

    return {"class_id": pred, "inference_mode": mode}
