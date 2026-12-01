#!/bin/bash
set -e

AWS_REGION="us-east-1"
CLUSTER_NAME="fraud-detection-cluster"
SERVICE_NAME="fraud-detection-service"

echo "Setting up AWS ECS infrastructure for fraud detection"
echo "==============================================="

# Create ECS cluster
echo "Creating ECS cluster..."
aws ecs create-cluster \
    --cluster-name $CLUSTER_NAME \
    --capacity-providers FARGATE \
    --default-capacity-provider-strategy capacityProvider=FARGATE,weight=1 \
    --region $AWS_REGION

# Create CloudWatch log group
echo "Creating CloudWatch log group..."
aws logs create-log-group \
    --log-group-name "/ecs/fraud-detection-api" \
    --region $AWS_REGION

# Create VPC and subnets (if needed)
echo "Setting up VPC and subnets..."
VPC_ID=$(aws ec2 create-vpc \
    --cidr-block 10.0.0.0/16 \
    --query 'Vpc.VpcId' \
    --output text \
    --region $AWS_REGION)

aws ec2 create-tags \
    --resources $VPC_ID \
    --tags Key=Name,Value=fraud-detection-vpc \
    --region $AWS_REGION

# Create internet gateway
IGW_ID=$(aws ec2 create-internet-gateway \
    --query 'InternetGateway.InternetGatewayId' \
    --output text \
    --region $AWS_REGION)

aws ec2 attach-internet-gateway \
    --vpc-id $VPC_ID \
    --internet-gateway-id $IGW_ID \
    --region $AWS_REGION

# Create subnets
SUBNET1_ID=$(aws ec2 create-subnet \
    --vpc-id $VPC_ID \
    --cidr-block 10.0.1.0/24 \
    --availability-zone ${AWS_REGION}a \
    --query 'Subnet.SubnetId' \
    --output text \
    --region $AWS_REGION)

SUBNET2_ID=$(aws ec2 create-subnet \
    --vpc-id $VPC_ID \
    --cidr-block 10.0.2.0/24 \
    --availability-zone ${AWS_REGION}b \
    --query 'Subnet.SubnetId' \
    --output text \
    --region $AWS_REGION)

# Create security group
SG_ID=$(aws ec2 create-security-group \
    --group-name fraud-detection-sg \
    --description "Security group for fraud detection API" \
    --vpc-id $VPC_ID \
    --query 'GroupId' \
    --output text \
    --region $AWS_REGION)

aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 8000 \
    --cidr 0.0.0.0/0 \
    --region $AWS_REGION

# Create Application Load Balancer
ALB_ARN=$(aws elbv2 create-load-balancer \
    --name fraud-detection-alb \
    --subnets $SUBNET1_ID $SUBNET2_ID \
    --security-groups $SG_ID \
    --scheme internet-facing \
    --type application \
    --query 'LoadBalancers[0].LoadBalancerArn' \
    --output text \
    --region $AWS_REGION)

# Create target group
TG_ARN=$(aws elbv2 create-target-group \
    --name fraud-detection-tg \
    --protocol HTTP \
    --port 8000 \
    --vpc-id $VPC_ID \
    --target-type ip \
    --health-check-path /health \
    --health-check-interval-seconds 30 \
    --health-check-timeout-seconds 5 \
    --healthy-threshold-count 2 \
    --unhealthy-threshold-count 3 \
    --query 'TargetGroups[0].TargetGroupArn' \
    --output text \
    --region $AWS_REGION)

# Create listener
aws elbv2 create-listener \
    --load-balancer-arn $ALB_ARN \
    --protocol HTTP \
    --port 80 \
    --default-actions Type=forward,TargetGroupArn=$TG_ARN \
    --region $AWS_REGION

echo "Infrastructure setup complete!"
echo "Resources created:"
echo "  VPC ID: $VPC_ID"
echo "  Subnet IDs: $SUBNET1_ID, $SUBNET2_ID"
echo "  Security Group ID: $SG_ID"
echo "  Load Balancer ARN: $ALB_ARN"
echo "  Target Group ARN: $TG_ARN"