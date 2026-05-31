from __future__ import annotations

import logging
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import PneumoniaDataset
from src.model import PneumoniaModel
from src.preprocessing import run_preprocessing
from src.trainer import PneumoniaTrainer
from src.utils import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    config = load_config("config/config.yaml")

    # 1. Automatic Preprocessing if processed folder is empty/missing
    processed_dir = Path(config["processed_data_dir"])
    train_dir = Path(config["train_dir"])
    val_dir = Path(config["val_dir"])

    if not processed_dir.exists() or not train_dir.exists() or not list(train_dir.iterdir()):
        logger.info("Processed dataset not found or empty. Starting automatic preprocessing from raw images...")
        run_preprocessing(config["raw_data_dir"], config["processed_data_dir"], config["image_size"])
    else:
        logger.info("Processed dataset found. Skipping preprocessing step.")

    # 2. Datasets & Dataloaders
    logger.info(f"Loading datasets from {train_dir} and {val_dir}...")
    train_dataset = PneumoniaDataset(str(train_dir), image_size=config["image_size"])
    val_dataset = PneumoniaDataset(str(val_dir), image_size=config["image_size"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # 3. Model & Loss & Optimizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PneumoniaModel(num_classes=config["num_classes"])
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    # 4. Trainer execution
    trainer = PneumoniaTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=config["epochs"],
        model_dir=config["model_dir"],
        model_name=config["model_name"],
    )

    trainer.fit()

    # 5. Export to ONNX after successful training
    py_model_path = Path(config["model_dir"]) / config["model_name"]
    onnx_model_path = Path(config["model_dir"]) / config["onnx_model_name"]
    if py_model_path.exists():
        logger.info("Training complete. Exporting best checkpoint to ONNX...")
        try:
            from src.export import export_to_onnx
            export_to_onnx(
                pytorch_path=py_model_path,
                onnx_path=onnx_model_path,
                num_classes=config["num_classes"],
                image_size=config["image_size"],
            )
        except Exception as e:
            logger.error(f"Failed to export to ONNX: {e}")


if __name__ == "__main__":
    main()
