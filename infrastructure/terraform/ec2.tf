resource "aws_security_group" "ml_app_sg" {
  name        = "ml-app-security-group"
  description = "Security group for ML inference and FastAPI service"

  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_iam_role" "ec2_mlflow_role" {
  name = "ec2-mlflow-access-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_policy" "s3_mlflow_access" {
  name        = "S3MLflowAccess"
  description = "Policy for accessing MLflow model artifacts in S3"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
      Resource = ["arn:aws:s3:::mlflow-artifacts-bucket", "arn:aws:s3:::mlflow-artifacts-bucket/*"]
    }]
  })
}

resource "aws_iam_role_policy_attachment" "attach_mlflow_policy" {
  role       = aws_iam_role.ec2_mlflow_role.name
  policy_arn = aws_iam_policy.s3_mlflow_access.arn
}

resource "aws_iam_instance_profile" "ec2_profile" {
  name = "ec2-mlflow-instance-profile"
  role = aws_iam_role.ec2_mlflow_role.name
}

resource "aws_instance" "ml_inference_server" {
  ami           = "ami-0dfcb1ef8550277af" # Amazon Linux 2 (HVM)
  instance_type = "t3.medium"

  iam_instance_profile = aws_iam_instance_profile.ec2_profile.name
  vpc_security_group_ids = [aws_security_group.ml_app_sg.id]

  user_data = <<-EOF
              #!/bin/bash
              yum update -y
              amazon-linux-extras install python3.8 -y
              pip3 install fastapi uvicorn mlflow boto3 torch torchvision scikit-learn pillow
              export MLFLOW_TRACKING_URI=$${MLFLOW_TRACKING_URI}
              export AWS_ACCESS_KEY_ID=$${AWS_ACCESS_KEY_ID}
              export AWS_SECRET_ACCESS_KEY=$${AWS_SECRET_ACCESS_KEY}
              # App deployment logic will be triggered here
              EOF

  tags = {
    Name = "FastAPI-ML-Inference"
  }
}