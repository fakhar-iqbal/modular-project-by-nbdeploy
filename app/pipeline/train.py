import os
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import logging
import copy
from tqdm import tqdm
from typing import Tuple, List, Dict, Any
from torch.utils.data import DataLoader
from app.pipeline.model import Model
from app.pipeline.dataset import get_dataloaders
from app.core.mlflow_config import setup_mlflow, log_training_params, log_metrics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train(
    model: nn.Module, 
    train_loader: DataLoader, 
    val_loader: DataLoader, 
    num_epochs: int = 30, 
    patience: int = 10, 
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[nn.Module, List[List[float]]]:
    """
    Function to train the model with early stopping and MLflow tracking.

    Input:
        model: The CNN model to be trained.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        num_epochs: Maximum number of epochs.
        patience: Number of epochs to wait for improvement before early stopping.
        lr: Learning rate.
        device: Device to train on (cuda/cpu).

    Output:
        model: Best version of the trained model.
        scores: A list containing [training_losses, validation_losses].
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')
    early_stop_counter = 0

    train_losses = []
    val_losses = []

    # MLflow parameter logging
    params = {
        "num_epochs": num_epochs,
        "patience": patience,
        "learning_rate": lr,
        "optimizer": "Adam",
        "criterion": "CrossEntropyLoss",
        "device": device
    }
    log_training_params(params)

    logger.info(f"Starting training on {device}...")

    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_train_loss = 0.0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        # --- Validation Phase ---
        model.eval()
        running_val_loss = 0.0
        correct = 0
        total = 0

        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        with torch.no_grad():
            for inputs, labels in val_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_accuracy = 100 * correct / total
        val_losses.append(epoch_val_loss)

        # Log metrics to MLflow
        metrics = {
            "train_loss": epoch_train_loss,
            "val_loss": epoch_val_loss,
            "val_accuracy": val_accuracy
        }
        log_metrics(metrics, step=epoch)

        logger.info(f"Epoch {epoch+1}: Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")

        # Early Stopping & Checkpointing
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
            # Log best model so far as artifact internally if needed
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            logger.info(f"Early stopping triggered after {epoch+1} epochs.")
            break

    # Load best weights
    model.load_state_dict(best_model_wts)
    
    # Log final model to MLflow
    with mlflow.start_run(nested=True):
        mlflow.pytorch.log_model(model, "bird_classifier_best_model")
        mlflow.log_metric("best_val_loss", best_loss)

    return model, [train_losses, val_losses]

def run_training_pipeline():
    """
    Orchestrates the entire training lifecycle.
    """
    setup_mlflow()
    
    # Environment variable configuration
    data_dir = os.getenv("DATASET_PATH", "./Noisy_birds")
    batch_size = int(os.getenv("BATCH_SIZE", 128))
    epochs = int(os.getenv("EPOCHS", 50))
    patience = int(os.getenv("PATIENCE", 10))
    lr = float(os.getenv("LEARNING_RATE", 0.001))
    model_save_path = os.getenv("MODEL_SAVE_PATH", "model.pth")

    # 1. Initialize MLflow Run
    with mlflow.start_run(run_name="bird_classification_training"):
        # 2. Get Dataloaders
        logger.info("Loading datasets...")
        train_loader, val_loader, _ = get_dataloaders(data_dir, batch_size=batch_size)

        # 3. Initialize Model
        logger.info("Initializing CNN model...")
        model = Model()

        # 4. Train Model
        trained_model, scores = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=epochs,
            patience=patience,
            lr=lr
        )

        # 5. Save Model Locally
        logger.info(f"Saving best model to {model_save_path}")
        torch.save(trained_model.state_dict(), model_save_path)
        
        # 6. Log final artifact
        mlflow.log_artifact(model_save_path)
        
        logger.info("Training pipeline completed successfully.")

if __name__ == "__main__":
    # Ensure local directory for dataset exists if running manually
    # In production/EC2, data should be pre-downloaded or mounted
    run_training_pipeline()