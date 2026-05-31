from __future__ import annotations

import logging
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class PneumoniaTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device | str = "cpu",
        epochs: int = 3,
        model_dir: str = "models",
        model_name: str = "pneumonia_model.pth",
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.epochs = epochs
        self.model_dir = Path(model_dir)
        self.model_name = model_name
        self.best_val_acc = 0.0

        # Ensure model directory exists
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self) -> tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float]:
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        val_loss = running_loss / total
        val_acc = correct / total
        return val_loss, val_acc

    def fit(self) -> None:
        logger.info(f"Starting training on device: {self.device} for {self.epochs} epochs.")
        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.evaluate()

            logger.info(
                f"Epoch [{epoch}/{self.epochs}] - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%"
            )

            # Check if this is the best model based on validation accuracy
            if val_acc >= self.best_val_acc:
                self.best_val_acc = val_acc
                save_path = self.model_dir / self.model_name
                torch.save(self.model.state_dict(), save_path)
                logger.info(f"--> Saved best model checkpoint to {save_path} with Val Acc: {val_acc*100:.2f}%")

        logger.info("Training complete.")
