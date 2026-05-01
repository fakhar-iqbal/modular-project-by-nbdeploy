import os
import logging
import mlflow
from torchvision import transforms
from typing import Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize MLflow tracking
# MLflow expects the experiment name to be set via environment variable or code
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("bird-classification-preprocess")

def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns the image transformation pipelines for training and testing.
    Applies standard ImageNet normalization as specified in the project context.
    """
    logger.info("Initializing image transformation pipelines.")

    # Log parameters to MLflow
    mlflow.log_params({
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    })

    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    mlflow.log_metric("transforms_initialized", 1)
    return train_transform, test_transform

if __name__ == "__main__":
    # Example of usage within the MLflow run context
    with mlflow.start_run():
        train_tf, test_tf = get_transforms()
        logger.info("Preprocessing pipeline ready.")
