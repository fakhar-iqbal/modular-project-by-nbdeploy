import os
import sys
import zipfile
import logging
import mlflow
from huggingface_hub import snapshot_download
from app.core.config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_and_extract_dataset() -> str:
    """
    Downloads the 'Noisy_birds' dataset from HuggingFace and extracts it locally.
    Ensures idempotency by checking for existence of the dataset folder.
    
    Returns:
        str: The path to the directory containing the dataset.
    """
    dataset_id = "RayanAi/Noisy_birds"
    target_dir = settings.LOCAL_DATASET_DIR
    
    # Initialize MLflow tracking
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    if os.path.exists(target_dir) and os.listdir(target_dir):
        logger.info(f"Dataset already exists at {target_dir}. Skipping download.")
        return target_dir

    logger.info(f"Starting dataset download from {dataset_id}...")
    
    with mlflow.start_run(run_name="dataset_ingestion") as run:
        mlflow.log_param("dataset_id", dataset_id)
        
        try:
            # Download dataset
            snapshot_download(repo_id=dataset_id, local_dir=target_dir, local_dir_use_symlinks=False)
            
            # Find the zip file
            zip_path = os.path.join(target_dir, "Noisy_birds.zip")
            
            if os.path.exists(zip_path):
                logger.info(f"Extracting {zip_path} to {target_dir}...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(target_dir)
                
                mlflow.log_artifact(target_dir, artifact_path="dataset_metadata")
                logger.info("Dataset extraction complete.")
            else:
                logger.error(f"Zip file not found at {zip_path}")
                raise FileNotFoundError(f"Expected file {zip_path} not found.")
                
        except Exception as e:
            logger.error(f"Error during ingestion: {str(e)}")
            mlflow.log_param("ingestion_status", "failed")
            raise e

    return target_dir

if __name__ == "__main__":
    # Direct execution for pipeline testing
    download_and_extract_dataset()