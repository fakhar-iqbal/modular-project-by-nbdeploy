import torch
import mlflow
import logging
from PIL import Image
from typing import Dict, Any
from app.pipeline.model import Model
from app.pipeline.preprocess import get_transforms
from app.core.config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelService:
    """
    Service layer for model inference, lifecycle management, and MLflow monitoring.
    """
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Model().to(self.device)
        self.class_mapping = {0: "budgie", 1: "canary", 2: "duckling", 3: "rubber duck"}
        
        # Load initial weights if available
        try:
            self.model.load_weights(settings.MODEL_PATH, map_location=self.device)
            logger.info(f"Model initialized from {settings.MODEL_PATH}")
        except Exception as e:
            logger.warning(f"Could not load pre-trained weights: {e}. Model is uninitialized.")

        _, self.transform = get_transforms()

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """
        Performs inference on a PIL image and logs the result to MLflow.
        """
        self.model.eval()
        
        # Preprocess input
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad(), mlflow.start_run(run_name="inference_run", nested=True):
            output = self.model(img_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            confidence, class_idx = torch.max(probs, 1)
            
            predicted_label = self.class_mapping[class_idx.item()]
            conf_score = confidence.item()

            # MLflow logging
            mlflow.log_metric("inference_confidence", conf_score)
            mlflow.log_param("predicted_class", predicted_label)

            logger.info(f"Prediction: {predicted_label} ({conf_score:.2f})")
            
            return {
                "label": predicted_label,
                "confidence": float(conf_score),
                "all_probabilities": {self.class_mapping[i]: float(probs[0][i]) for i in range(len(self.class_mapping))}
            }

    def reload_model(self, model_path: str):
        """
        Updates model weights during runtime.
        """
        logger.info(f"Reloading model from {model_path}")
        self.model.load_weights(model_path, map_location=self.device)
        mlflow.log_param("model_version_loaded", model_path)

# Instantiate the service globally for the FastAPI application
model_service = ModelService()