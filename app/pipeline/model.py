import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import mlflow
import mlflow.pytorch
from typing import Optional

class Model(nn.Module):
    """
    CNN Model for image classification (budgie, rubber duck, canary, duckling).
    Architecture: 2 Convolutional layers followed by 3 Linear layers.
    """
    def __init__(self):
        super(Model, self).__init__()
        # Based on input dimensions typically 128x128x3
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        # After 2 pools, input size reduced: 128 -> 64 -> 32. 
        # Calculations for flattened linear input based on 128x128 input:
        self.fc1 = nn.Linear(16 * 29 * 29, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def load_weights(self, model_path: str, map_location: Optional[str] = None):
        """
        Safely load weights from a .pth file.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model weights not found at {model_path}")
        
        device = map_location or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.load_state_dict(torch.load(model_path, map_location=device))
        self.eval()

def initialize_mlflow():
    """
    Initialize MLflow tracking using environment variables.
    Expects MLFLOW_TRACKING_URI and MLFLOW_EXPERIMENT_NAME.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "bird_classifier_experiment")
    
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

def log_model_artifact(model: nn.Module, model_name: str = "bird_cnn"):
    """
    Log the PyTorch model to MLflow.
    """
    with mlflow.start_run():
        mlflow.pytorch.log_model(model, model_name)
        print(f"Model logged to MLflow successfully.")

# Initialize infrastructure integration
initialize_mlflow()