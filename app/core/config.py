import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List

class Settings(BaseSettings):
    """
    Application configuration settings using Pydantic BaseSettings.
    Managed via environment variables.
    """
    # Environment Configuration
    APP_NAME: str = "BirdClassifierAPI"
    ENVIRONMENT: str = "production"
    
    # MLflow Tracking Configuration
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "noisy-bird-classification"

    # AWS Configuration for EC2 deployment
    AWS_REGION: str = "us-east-1"
    
    # Model Artifact Configuration
    MODEL_PATH: str = "/app/models/model.pth"
    LOCAL_DATASET_DIR: str = "./Noisy_birds"
    
    # Hyperparameters from notebook context
    BATCH_SIZE: int = 128
    NUM_WORKERS: int = 2
    LEARNING_RATE: float = 0.001
    NUM_EPOCHS: int = 30
    PATIENCE: int = 30
    
    # Image processing constants
    ALLOWED_CLASSES: List[str] = ["budgie", "canary", "duckling", "rubber duck"]
    
    # Pydantic Settings Configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Instantiate global settings
settings = Settings()