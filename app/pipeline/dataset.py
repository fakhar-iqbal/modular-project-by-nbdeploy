import os
import torch
import logging
import mlflow
from PIL import Image
from typing import List, Optional, Tuple
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from app.pipeline.preprocess import get_transforms

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MLflow tracking
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("bird-classification-dataset")

class Birddataset(Dataset):
    """
    Custom Dataset class for bird image classification.
    Handles labeled and unlabeled data based on directory structure and filters.
    """
    def __init__(self, image_dir: str, allowed_classes: List[str], transform=None, dataset_type: str = None):
        self.image_dir = image_dir
        self.allowed_classes = allowed_classes
        self.transform = transform
        self.dataset_type = dataset_type
        self.image_paths = []
        self.labels = []

        self._load_dataset()
        logger.info(f"Initialized {dataset_type} dataset with {len(self.image_paths)} images.")

    def _load_dataset(self):
        # Scans directory for images and maps them to allowed classes
        for class_name in os.listdir(self.image_dir):
            if class_name in self.allowed_classes:
                class_dir = os.path.join(self.image_dir, class_name)
                if os.path.isdir(class_dir):
                    for img_name in os.listdir(class_dir):
                        self.image_paths.append(os.path.join(class_dir, img_name))
                        self.labels.append(self.allowed_classes.index(class_name))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_dataloaders(image_dir: str, batch_size: int = 128) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Factory function to generate train, validation, and unlabeled dataloaders.
    """
    with mlflow.start_run(run_name="dataloader_initialization"):
        mlflow.log_param("batch_size", batch_size)

        train_tf, test_tf = get_transforms()
        allowed_classes = ["budgie", "canary", "duckling", "rubber duck"]

        train_dataset = Birddataset(image_dir, allowed_classes, transform=train_tf, dataset_type='Train')
        val_dataset = Birddataset(image_dir, allowed_classes, transform=test_tf, dataset_type='Test')
        unlabeled_dataset = Birddataset(image_dir, ["unlabeled"], transform=test_tf, dataset_type='Unlabeled')

        num_workers = int(os.getenv("NUM_WORKERS", 2))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        mlflow.log_metric("train_size", len(train_dataset))
        mlflow.log_metric("val_size", len(val_dataset))
        mlflow.log_metric("unlabeled_size", len(unlabeled_dataset))

        return train_loader, val_loader, unlabeled_loader

if __name__ == "__main__":
    # Example instantiation for local verification
    data_dir = os.getenv("DATASET_PATH", "./Noisy_birds")
    if os.path.exists(data_dir):
        train_dl, val_dl, un_dl = get_dataloaders(data_dir)
        logger.info("Dataloaders successfully created.")