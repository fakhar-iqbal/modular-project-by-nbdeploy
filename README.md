# Bird Classification API Deployment Guide

As the lead engineer on this project, I have designed this deployment guide to ensure a seamless transition from local development to production on AWS EC2. This project utilizes a FastAPI backend, PyTorch for deep learning, and MLflow for experiment tracking, all managed by Terraform.

---

## Overview
This application provides a high-performance REST API for bird classification. It uses a custom CNN architecture (`app/pipeline/model.py`) to classify images. 
- **Architecture**: A modular FastAPI service with a decoupled pipeline layer for data ingestion, preprocessing, and model inference.
- **Tech Stack**: Python 3.10+, FastAPI, PyTorch, MLflow, and Terraform for AWS IaC.
- **Design Philosophy**: The service is built to be "model-agnostic" at the API layer, allowing `app/services/model_service.py` to handle inference while `app/pipeline/` manages the data lifecycle.

---

## Prerequisites
- **Python**: 3.10 or 3.11
- **Terraform**: v1.5.0+
- **AWS CLI**: Configured with `aws configure` and sufficient IAM permissions for EC2.
- **OS**: Linux (Ubuntu 22.04 LTS recommended for EC2).

---

## Project Structure
```text
.
├── app/                  # Main Application logic
│   ├── api/              # API Route definitions
│   ├── core/             # Configuration & MLflow integration
│   ├── models/           # Pydantic Schemas for data validation
│   ├── pipeline/         # PyTorch dataset, model, and training logic
│   └── services/         # Inference orchestration layer
├── gateway/              # Go-based gateway for high-concurrency requests
├── infrastructure/       # Terraform IaC files
│   └── terraform/        # EC2 instance configuration
├── requirements.txt      # Project dependencies
└── .env.example          # Environment configuration template
```

---

## Local Setup
```bash
# Clone the repository
git clone <repo-url>
cd bird-classification-api

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your specific AWS and MLflow settings
```

---

## Environment Variables

| Variable | Required | Description | Example Value |
| :--- | :--- | :--- | :--- |
| `MLFLOW_TRACKING_URI` | Yes | Endpoint for MLflow experiment logging | `http://localhost:5000` |
| `MLFLOW_EXPERIMENT_NAME` | Yes | Name for MLflow experiment grouping | `bird_classification_noisy` |
| `MODEL_SAVE_PATH` | Yes | Local filesystem path to load/save weights | `/models/cnn_baseline.pth` |
| `NUM_WORKERS` | No | Parallel data loading workers | `4` |
| `DATASET_PATH` | Yes | Path to raw/processed bird images | `./data/raw` |
| `BATCH_SIZE` | Yes | Samples processed per forward pass | `32` |
| `EPOCHS` | Yes | Number of training iterations | `50` |
| `PATIENCE` | No | Early stopping threshold | `5` |
| `LEARNING_RATE` | Yes | Optimizer learning rate | `0.001` |

---

## Running Locally
**Development Mode:**
```bash
# Run using Uvicorn
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Verify the health check endpoint: `http://localhost:8000/api/v1/health`.

---

## API Endpoints

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | No | System health check |
| `POST` | `/api/v1/predict` | No | Submit image for bird classification |

---

## Terraform Infrastructure
The `infrastructure/terraform/ec2.tf` file defines the AWS environment.

**Workflow:**
```bash
cd infrastructure/terraform
terraform init
terraform plan -out=deploy.plan
terraform apply "deploy.plan"
```
*To destroy:* `terraform destroy` (Warning: This will terminate the EC2 instance).

---

## AWS EC2 Deployment
1. **Provision**: Run the Terraform commands above to launch the EC2 instance.
2. **Access**: SSH into the instance: `ssh -i <key.pem> ubuntu@<ec2-public-ip>`.
3. **Setup Environment**:
   ```bash
   sudo apt update && sudo apt install python3-pip -y
   git clone <repo-url>
   cd bird-classification-api
   pip install -r requirements.txt
   ```
4. **Process Manager**: Use Systemd to keep the app running. Create `/etc/systemd/system/bird-api.service`.
   ```ini
   [Unit]
   Description=Bird Classification FastAPI
   [Service]
   WorkingDirectory=/home/ubuntu/bird-classification-api
   ExecStart=/usr/bin/python3 -m uvicorn app.main:app --host 0.0.0.0 --port 80
   Restart=always
   [Install]
   WantedBy=multi-user.target
   ```
5. **Start**: `sudo systemctl enable --now bird-api`.

---

## Production Checklist
- [ ] **Secret Management**: Do not hardcode AWS keys in `.env`. Use AWS IAM Roles (Instance Profiles) defined in `ec2.tf`.
- [ ] **Production Web Server**: Replace `uvicorn` development server with `gunicorn` + `uvicorn` workers.
- [ ] **Data Persistence**: Ensure the `MODEL_SAVE_PATH` points to an EFS or EBS volume to prevent loss during instance restarts.
- [ ] **Monitoring**: Enable `mlflow` server logging to a persistent S3 bucket.

---

## Troubleshooting

1. **`ModuleNotFoundError`**: Ensure you are using the venv and `requirements.txt` was installed. Run `pip list` to verify `torch`.
2. **`CUDA Out of Memory`**: Reduce `BATCH_SIZE` in your `.env` file if running on a small EC2 instance (e.g., `t3.medium`).
3. **Terraform `AccessDenied`**: Verify your AWS credentials and that your IAM user has `ec2:RunInstances` permissions.
4. **Port 80/8000 Busy**: If using systemd, verify no other process is holding the port (`sudo lsof -i :80`).
5. **MLflow Connection Error**: Ensure the `MLFLOW_TRACKING_URI` is reachable from the EC2 instance. If using a remote server, update your Security Group to allow traffic on port 5000.
6. **Weight Loading Failure**: Verify the model weights exist at `MODEL_SAVE_PATH` and that the file permissions allow read access for the service user.