#!/bin/bash
set -e

# Configuration
AWS_ACCOUNT_ID="YOUR_ACCOUNT_ID"
AWS_REGION="us-east-1"
ECR_REPOSITORY="fraud-detection"
IMAGE_TAG=${1:-latest}

echo "Building and deploying fraud detection API to AWS ECS"
echo "==============================================="

# Get AWS account ID
if [ "$AWS_ACCOUNT_ID" = "YOUR_ACCOUNT_ID" ]; then
    AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
fi

ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPOSITORY}"

echo "Configuration:"
echo "  AWS Account: $AWS_ACCOUNT_ID"
echo "  AWS Region: $AWS_REGION"
echo "  ECR Repository: $ECR_URI"
echo "  Image Tag: $IMAGE_TAG"

# Login to ECR
echo "Logging in to Amazon ECR..."
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ECR_URI

# Create ECR repository if it doesn't exist
echo "Creating ECR repository (if not exists)..."
aws ecr describe-repositories --repository-names $ECR_REPOSITORY --region $AWS_REGION 2>/dev/null || \
aws ecr create-repository --repository-name $ECR_REPOSITORY --region $AWS_REGION

# Build Docker image
echo "Building Docker image..."
docker build -t $ECR_REPOSITORY:$IMAGE_TAG .

# Tag image for ECR
echo "Tagging image for ECR..."
docker tag $ECR_REPOSITORY:$IMAGE_TAG $ECR_URI:$IMAGE_TAG

# Push image to ECR
echo "Pushing image to ECR..."
docker push $ECR_URI:$IMAGE_TAG

echo "Image successfully pushed to ECR: $ECR_URI:$IMAGE_TAG"

# Update ECS service (if exists)
echo "Updating ECS service..."
if aws ecs describe-services --cluster fraud-detection-cluster --services fraud-detection-service --region $AWS_REGION 2>/dev/null; then
    aws ecs update-service \
        --cluster fraud-detection-cluster \
        --service fraud-detection-service \
        --force-new-deployment \
        --region $AWS_REGION
    echo "ECS service update initiated"
else
    echo "ECS service not found. Please create the service manually."
fi

echo "Deployment complete!"