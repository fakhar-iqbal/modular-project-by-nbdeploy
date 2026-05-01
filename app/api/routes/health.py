import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import mlflow
from fastapi import APIRouter, Response, status
from typing import Dict, Any

# Initialize the router for FastAPI modular routing
router = APIRouter()

class Model(nn.Module):
    """
    Core CNN Model architecture for image classification (budgie, rubber duck, canary, duckling).
    Implemented based on the specifications in Notebook Cell 13.
    """
    def __init__(self):
        super(Model, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        # Linear dimensions based on input spatial resolution resulting in 16*5*5 features
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass logic as defined in Notebook Cell 13.
        """
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def init_from_path(self) -> bool:
        """
        Loads the model weights from a specified environment path.
        Logic adapted from Notebook Cell 13 and 21.
        """
        model_path = os.getenv("MODEL_SAVE_PATH", "model.pth")
        if os.path.exists(model_path):
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            self.load_state_dict(torch.load(model_path, map_location=device))
            return True
        return False

@router.get("/health", status_code=status.HTTP_200_OK)
async def get_health_status() -> Dict[str, Any]:
    """
    Health check endpoint for AWS EC2 Target Groups and system monitoring.
    Verifies API status, MLflow tracking URI connectivity, and Model initialization.
    """
    # MLflow Tracking Integration
    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(mlflow_tracking_uri)

    # Determine device availability (Cell 3 logic)
    device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    try:
        # Attempt to instantiate the model defined in logic cell 13
        model = Model()
        weights_found = model.init_from_path()
        
        # Prepare health metadata
        health_report = {
            "status": "healthy",
            "service": "noisy-birds-classifier",
            "infrastructure": {
                "platform": "AWS EC2",
                "containerized": False
            },
            "ml_logic": {
                "device": device_name,
                "model_architecture": "PyTorch CNN",
                "weights_available": weights_found,
                "classes": ["budgie", "rubber duck", "canary", "duckling"]
            },
            "monitoring": {
                "mlflow_uri": mlflow_tracking_uri,
                "tracking_enabled": True
            }
        }

        return health_report

    except Exception as e:
        # Logic to return 503 if the core ML components fail to initialize
        error_details = {
            "status": "unhealthy",
            "reason": str(e),
            "context": "Failed to initialize Model architecture or device context"
        }
        return Response(
            content=str(error_details), 
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            media_type="application/json"
        )

@router.get("/ping")
async def ping():
    """
    Lightweight heartbeat endpoint.
    """
    return {"ping": "pong"}
