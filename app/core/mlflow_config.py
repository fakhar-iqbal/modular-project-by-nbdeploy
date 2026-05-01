import mlflow
import logging
from typing import Dict, Any
from app.core.config import settings

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_mlflow():
    """
    Initializes the MLflow tracking environment using settings from the global config.
    Sets the tracking URI and ensures the experiment exists.
    """
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        logger.info(f"MLflow tracking initialized at {settings.MLFLOW_TRACKING_URI}")
        logger.info(f"Active experiment: {settings.MLFLOW_EXPERIMENT_NAME}")
    except Exception as e:
        logger.error(f"Failed to initialize MLflow: {e}")
        raise

def log_training_params(params: Dict[str, Any]):
    """
    Logs hyperparameters to the active MLflow run.
    """
    with mlflow.start_run(nested=True):
        mlflow.log_params(params)
        logger.info("Hyperparameters logged to MLflow.")

def log_metrics(metrics: Dict[str, float], step: int = None):
    """
    Logs model metrics to the active MLflow run.
    """
    mlflow.log_metrics(metrics, step=step)

def log_model_artifact(model_path: str, artifact_path: str = "model"):
    """
    Logs the trained PyTorch model as an MLflow artifact.
    """
    if mlflow.active_run():
        mlflow.pytorch.log_model(None, artifact_path, registered_model_name="BirdClassifier")
        logger.info(f"Model artifact logged from {model_path}")
    else:
        with mlflow.start_run():
            mlflow.pytorch.log_model(None, artifact_path)
            logger.info("Started new run to log model artifact.")

# Initialize on module import
setup_mlflow()