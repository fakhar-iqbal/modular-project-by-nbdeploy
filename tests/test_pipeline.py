import pytest
import torch
import os
import mlflow
from unittest.mock import MagicMock, patch
from app.pipeline.model import Model
from app.pipeline.dataset import Birddataset
from torchvision import transforms

# --- Test Configuration ---
# Ensure MLflow is not trying to hit a real remote server during tests
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlruns.db"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "test_experiment"

@pytest.fixture
def sample_model():
    """Fixture to provide the CNN model."""
    return Model()

@pytest.fixture
def transform():
    """Standard normalization transform for testing."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# --- Test Cases ---

def test_model_output_dimensions(sample_model):
    """
    Verify that the model outputs the correct dimensions (Batch Size, Classes).
    Target: (128, 4) for a batch of 128 images.
    """
    batch_size = 128
    # Simulate dummy input tensor: (Batch, Channels, Height, Width)
    dummy_input = torch.randn(batch_size, 3, 128, 128)
    
    with torch.no_grad():
        output = sample_model(dummy_input)
    
    assert output.shape == (batch_size, 4), f"Expected shape (128, 4), got {output.shape}"

def test_dataset_loading_logic():
    """
    Test the Birddataset initialization without requiring actual image files.
    We mock os.listdir and os.path.isdir to simulate the directory structure.
    """
    with patch("os.listdir") as mock_listdir, \
         patch("os.path.isdir") as mock_isdir, \
         patch("PIL.Image.open"):
        
        # Setup mock behavior
        mock_listdir.side_effect = [["budgie", "canary"], ["bird1.jpg"], ["bird2.jpg"]]
        mock_isdir.return_value = True
        
        dataset = Birddataset(
            image_dir="./fake_dir",
            allowed_classes=["budgie", "canary"],
            dataset_type="Train"
        )
        
        # Verify dataset length
        assert len(dataset) == 2, "Dataset should contain 2 images based on mocks"
        assert dataset.labels[0] == 0, "Budgie should be index 0"
        assert dataset.labels[1] == 1, "Canary should be index 1"

def test_mlflow_integration():
    """
    Ensure MLflow context starts correctly for tracking.
    """
    mlflow.set_experiment("test_experiment")
    with mlflow.start_run() as run:
        mlflow.log_param("test_param", "test_value")
        assert run.info.run_id is not None
        
        # Clean up
        mlflow.end_run()

def test_model_weight_loading_exception():
    """
    Verify that the model raises FileNotFoundError if weights are missing.
    """
    model = Model()
    with pytest.raises(FileNotFoundError):
        model.load_weights("non_existent_file.pth")

if __name__ == "__main__":
    pytest.main([__file__])