from __future__ import annotations

import logging
from pathlib import Path
import torch
from src.model import PneumoniaModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def export_to_onnx(
    pytorch_path: str | Path,
    onnx_path: str | Path,
    num_classes: int = 2,
    image_size: int = 224,
) -> None:
    """Exports a trained PyTorch PneumoniaModel checkpoint to ONNX format."""
    pytorch_path = Path(pytorch_path)
    onnx_path = Path(onnx_path)

    if not pytorch_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found at: {pytorch_path}")

    logger.info(f"Loading trained weights from {pytorch_path}...")
    model = PneumoniaModel(num_classes=num_classes)
    model.load_state_dict(torch.load(pytorch_path, map_location="cpu"))
    model.eval()

    logger.info(f"Exporting model to ONNX format at {onnx_path}...")
    dummy_input = torch.randn(1, 3, image_size, image_size)

    # Ensure parent directory for onnx path exists
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Exporting the model
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=14,  # Use standard robust opset
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},  # allow dynamic batch size
            "output": {0: "batch_size"},
        },
    )
    logger.info("ONNX export completed successfully!")


if __name__ == "__main__":
    from src.utils import load_config
    config = load_config("config/config.yaml")

    py_path = Path(config["model_dir"]) / config["model_name"]
    on_path = Path(config["model_dir"]) / config["onnx_model_name"]

    export_to_onnx(
        pytorch_path=py_path,
        onnx_path=on_path,
        num_classes=config["num_classes"],
        image_size=config["image_size"],
    )
