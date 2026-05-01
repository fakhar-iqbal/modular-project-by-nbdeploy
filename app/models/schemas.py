from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from enum import Enum

class BirdCategory(str, Enum):
    """
    Enumeration of the bird categories supported by the classification model
    as defined in the problem definition (Cell 1).
    """
    BUDGIE = "budgie"
    CANARY = "canary"
    DUCKLING = "duckling"
    RUBBER_DUCK = "rubber duck"

class PredictionRequest(BaseModel):
    """
    Schema for the incoming prediction request.
    Supports base64 encoded image strings for modular processing.
    """
    image_base64: str = Field(
        ..., 
        description="Base64 encoded string of the image (JPG/PNG).",
        example="/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCABAAEADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZnaGlqc3R1dnd4eXqGh4iJipKTlJWWl5iZmqjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD/AD/g="
    )

class PredictionResponse(BaseModel):
    """
    Schema for the classification result output.
    Provides high-cohesion data including the predicted label and distribution.
    """
    predicted_class: BirdCategory = Field(..., description="The label with the highest confidence score.")
    confidence: float = Field(..., description="The confidence score of the predicted class (0.0 to 1.0).")
    probabilities: Dict[BirdCategory, float] = Field(
        ..., 
        description="Mapping of all bird categories to their respective confidence scores."
    )
    model_info: Dict[str, str] = Field(
        default_factory=lambda: {"model_name": "CNN_Bird_Classifier", "framework": "PyTorch"},
        description="Metadata about the model used for inference."
    )

class ModelMetrics(BaseModel):
    """
    Schema for reporting training/validation metrics, intended for use with MLflow tracking logic.
    """
    epoch: int
    train_loss: float
    val_loss: float
    f1_score: Optional[float] = None

class SystemStatus(BaseModel):
    """
    Infrastructure health check schema for EC2 deployment.
    """
    status: str = "healthy"
    version: str = "1.0.0"
    mlflow_tracking_active: bool = True

class TrainingConfig(BaseModel):
    """
    Schema representing the training hyperparameters used in Cell 20.
    """
    num_epochs: int = Field(30, ge=1)
    batch_size: int = Field(128, ge=1)
    learning_rate: float = Field(0.001, gt=0)
    patience: int = Field(30, ge=0)
    device: str = Field("cuda", description="Target device: 'cuda' or 'cpu'")