from typing import Generator
from fastapi import Depends, HTTPException, status
from app.services.model_service import ModelService
import logging

# Configure logger
logger = logging.getLogger(__name__)

# Instantiate the service as a singleton for the FastAPI lifecycle
# The service manages its own device state and MLflow context
_model_service = ModelService()

def get_model_service() -> ModelService:
    """
    FastAPI dependency injection provider for the ModelService.
    
    This ensures that the model is loaded once and shared across all endpoints,
    maintaining high-cohesion access to the underlying model state and 
    MLflow tracking functionality.
    """
    if _model_service is None:
        logger.error("ModelService is not initialized.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service is currently unavailable or improperly configured."
        )
    return _model_service

# Usage example for routes:
# @app.post("/predict")
# async def predict(request: PredictionRequest, service: ModelService = Depends(get_model_service)):
#     return service.predict(request.image)
