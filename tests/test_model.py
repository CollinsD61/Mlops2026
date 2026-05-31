import torch

from src.model import PneumoniaModel


def test_model_output_shape() -> None:
    model = PneumoniaModel(num_classes=2)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)

    assert y.shape == (2, 2)
