from __future__ import annotations

import logging
from pathlib import Path
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def preprocess_split(raw_split_dir: Path, processed_split_dir: Path, image_size: int = 224) -> None:
    """Processes images from one split (e.g. train/test) by resizing and saving them."""
    if not raw_split_dir.exists():
        logger.warning(f"Raw split directory not found: {raw_split_dir}")
        return

    # Find classes
    class_names = [p.name for p in raw_split_dir.iterdir() if p.is_dir()]
    for class_name in class_names:
        raw_class_dir = raw_split_dir / class_name
        processed_class_dir = processed_split_dir / class_name
        processed_class_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Processing class '{class_name}' from {raw_class_dir} to {processed_class_dir}...")
        image_paths = list(raw_class_dir.rglob("*"))
        image_paths = [p for p in image_paths if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

        count = 0
        for img_path in image_paths:
            try:
                with Image.open(img_path) as img:
                    img_resized = img.convert("RGB").resize((image_size, image_size))
                    # Save with some compression to save space
                    img_resized.save(processed_class_dir / img_path.name, "JPEG", quality=85)
                count += 1
            except Exception as e:
                logger.error(f"Error processing image {img_path}: {e}")

        logger.info(f"Successfully processed {count}/{len(image_paths)} images for class '{class_name}'")


def run_preprocessing(raw_dir: str, processed_dir: str, image_size: int = 224) -> None:
    """Main entrypoint for processing raw dataset into resized processed dataset."""
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)

    logger.info("Starting dataset preprocessing...")
    for split in ["train", "test"]:
        raw_split = raw_path / split
        processed_split = processed_path / split
        preprocess_split(raw_split, processed_split, image_size)
    logger.info("Dataset preprocessing finished successfully!")


if __name__ == "__main__":
    from src.utils import load_config
    config = load_config("config/config.yaml")
    run_preprocessing(config["raw_data_dir"], config["processed_data_dir"], config["image_size"])
