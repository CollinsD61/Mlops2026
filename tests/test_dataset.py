from pathlib import Path

from PIL import Image

from src.dataset import PneumoniaDataset


def _write_dummy_image(path: Path, size: int = 64) -> None:
    image = Image.new("RGB", (size, size), color=(120, 120, 120))
    image.save(path)


def test_dataset_image_size(tmp_path: Path) -> None:
    class_a = tmp_path / "normal"
    class_b = tmp_path / "pneumonia"
    class_a.mkdir(parents=True)
    class_b.mkdir(parents=True)

    _write_dummy_image(class_a / "a.jpg")
    _write_dummy_image(class_b / "b.jpg")

    dataset = PneumoniaDataset(str(tmp_path), image_size=128)
    image, label = dataset[0]

    assert image.shape == (3, 128, 128)
    assert label in {0, 1}
