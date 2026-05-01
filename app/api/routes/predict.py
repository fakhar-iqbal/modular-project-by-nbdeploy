import base64
import io
import logging
import mlflow
from fastapi import APIRouter, Depends, HTTPException, status
from PIL import Image
from app.models.schemas import PredictionRequest, PredictionResponse
from app.services.model_service import ModelService
from app.api.deps import get_model_service

# Configure logger for observability on EC2
logger = logging.getLogger(__name__)

router = APIRouter()

@router.post(
    "/predict", 
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify bird images",
    description="Accepts a base64 encoded image and returns the classification prediction using the CNN model."
)
async def predict_bird_image(
    request: PredictionRequest,
    service: ModelService = Depends(get_model_service)
) -> PredictionResponse:
    """
    Endpoint to classify bird images. 
    Integrates with MLflow to track inference requests.
    """
    try:
        # 1. Decode base64 image
        try:
            image_data = base64.b64decode(request.image_base64)
            image = Image.open(io.BytesIO(image_data)).convert('RGB')
        except Exception as e:
            logger.error(f"Image decoding failed: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, 
                detail="Invalid base64 image data."
            )

        # 2. Perform Prediction using ModelService
        # ModelService.predict encapsulates the transformation and model forward pass
        prediction_result = service.predict(image)

        # 3. Log inference metadata to MLflow
        # We log the prediction class as a metric or parameter if tracking is enabled
        try:
            with mlflow.start_run(run_name="inference_request", nested=True):
                mlflow.log_param("predicted_class", prediction_result["predicted_class"])
                mlflow.log_metric("confidence", prediction_result["confidence"])
        except Exception as e:
            # Non-blocking log failure
            logger.warning(f"MLflow logging failed during inference: {str(e)}")

        # 4. Return structured response
        return PredictionResponse(
            predicted_class=prediction_result["predicted_class"],
            confidence=prediction_result["confidence"],
            probabilities=prediction_result["probabilities"]
        )

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Internal prediction error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the prediction."
        )