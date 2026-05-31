from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass
class DatasetConfig:
    root_dir: str
    image_size: int = 224


class PneumoniaDataset(Dataset):
    def __init__(self, root_dir: str, image_size: int = 224) -> None:
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.class_names = self._find_classes(self.root_dir)
        self.samples = self._make_dataset(self.root_dir, self.class_names)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, label

    @staticmethod
    def _find_classes(root_dir: Path) -> List[str]:
        class_names = sorted([p.name for p in root_dir.iterdir() if p.is_dir()])
        if not class_names:
            raise ValueError("No class folders found in dataset root.")
        return class_names

    @staticmethod
    def _make_dataset(root_dir: Path, class_names: List[str]) -> List[Tuple[Path, int]]:
        samples: List[Tuple[Path, int]] = []
        for label, class_name in enumerate(class_names):
            class_dir = root_dir / class_name
            for image_path in class_dir.rglob("*"):
                if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    samples.append((image_path, label))
        if not samples:
            raise ValueError("No images found under dataset root.")
        return samples
