import torch
import torch.nn as nn
import mlflow
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate_model(
    model: nn.Module, 
    dataloader: DataLoader, 
    criterion: nn.Module, 
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, float]:
    """
    Evaluates the model on the test dataset and logs metrics to MLflow.
    """
    model.to(device)
    model.eval()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = running_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    metrics = {
        "test_loss": avg_loss,
        "test_accuracy": accuracy,
        "test_f1_score": f1
    }
    
    # Log to MLflow
    if mlflow.active_run():
        mlflow.log_metrics(metrics)
        logger.info(f"Evaluation Metrics: {metrics}")
    
    return metrics

def calculate_and_log_metrics(model: nn.Module, loader: DataLoader, criterion: nn.Module):
    """
    Helper to perform evaluation and bridge logic to external monitoring.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    with mlflow.start_run(run_name="evaluation_phase"):
        metrics = evaluate_model(model, loader, criterion, device)
        
        # Param logging for experiment tracking
        mlflow.log_params({
            "device": str(device),
            "criterion": str(type(criterion).__name__)
        })
        
    return metrics

def plot_losses_to_mlflow(training_losses: List[float], validation_losses: List[float]):
    """
    Instead of plt.show(), logs loss curves to MLflow artifacts.
    """
    if not mlflow.active_run():
        logger.warning("No active MLflow run found. Cannot log loss artifacts.")
        return

    for i, (train_loss, val_loss) in enumerate(zip(training_losses, validation_losses)):
        mlflow.log_metric("train_loss", train_loss, step=i)
        mlflow.log_metric("val_loss", val_loss, step=i)
    
    logger.info("Losses logged to MLflow successfully.")