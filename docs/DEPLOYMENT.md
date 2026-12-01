# 🚀 Deployment Guide

## Overview

This guide provides comprehensive instructions for deploying the Fraud Detection API to various environments, from local development to production cloud deployment.

## Prerequisites

- **Docker**: Version 20.0+
- **Python**: 3.10+
- **AWS CLI**: Latest version (for AWS deployment)
- **8GB+ RAM**: For model training and inference

## Local Development Deployment

### 1. Direct Python Execution

```bash
# Clone and setup
git clone <repository-url>
cd fraud-detection-v2

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your configuration

# Start the API
python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Access Points:**
- API: http://localhost:8000
- Documentation: http://localhost:8000/docs
- Health: http://localhost:8000/health

### 2. Docker Development

```bash
# Build development image
docker build -f deployment/docker/Dockerfile -t fraud-detection:dev .

# Run container
docker run -p 8000:8000 -v $(pwd):/app fraud-detection:dev

# Or use docker-compose
docker-compose up --build
```

## Production Deployment

### 1. Docker Production Build

```bash
# Build production image
docker build -f deployment/docker/Dockerfile.prod -t fraud-detection:latest .

# Run production container
docker run -d \
  --name fraud-detection-api \
  -p 8000:8000 \
  -e API_KEY=your-secure-api-key \
  -e LOG_LEVEL=INFO \
  fraud-detection:latest

# Verify deployment
curl http://localhost:8000/health
```

### 2. Docker Compose Production

```yaml
# docker-compose.prod.yml
version: '3.8'

services:
  api:
    image: fraud-detection:latest
    ports:
      - "8000:8000"
    environment:
      - API_KEY=${API_KEY}
      - LOG_LEVEL=INFO
      - PROMETHEUS_ENABLED=true
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus/fraud_detection_rules.yml:/etc/prometheus/rules.yml
    restart: unless-stopped
```

```bash
# Deploy with compose
docker-compose -f docker-compose.prod.yml up -d

# Scale API instances
docker-compose -f docker-compose.prod.yml up -d --scale api=3
```

## AWS ECS Deployment

### 1. Prerequisites Setup

```bash
# Install AWS CLI
aws configure

# Create ECR repository
aws ecr create-repository --repository-name fraud-detection

# Get login token
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
```

### 2. Image Preparation

```bash
# Build and tag image
docker build -f deployment/docker/Dockerfile.prod -t fraud-detection:latest .
docker tag fraud-detection:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/fraud-detection:latest

# Push to ECR
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/fraud-detection:latest
```

### 3. ECS Task Definition

```json
{
  "family": "fraud-detection-task",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "4096",
  "executionRoleArn": "arn:aws:iam::<account-id>:role/ecsTaskExecutionRole",
  "taskRoleArn": "arn:aws:iam::<account-id>:role/ecsTaskRole",
  "containerDefinitions": [
    {
      "name": "fraud-detection-api",
      "image": "<account-id>.dkr.ecr.us-east-1.amazonaws.com/fraud-detection:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "essential": true,
      "environment": [
        {"name": "API_HOST", "value": "0.0.0.0"},
        {"name": "API_PORT", "value": "8000"},
        {"name": "LOG_LEVEL", "value": "INFO"}
      ],
      "secrets": [
        {
          "name": "API_KEY",
          "valueFrom": "arn:aws:secretsmanager:us-east-1:<account-id>:secret:fraud-detection-api-key"
        }
      ],
      "healthCheck": {
        "command": ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
        "interval": 30,
        "timeout": 5,
        "retries": 3,
        "startPeriod": 60
      },
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/fraud-detection",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

### 4. ECS Service Configuration

```json
{
  "serviceName": "fraud-detection-service",
  "cluster": "fraud-detection-cluster",
  "taskDefinition": "fraud-detection-task",
  "desiredCount": 2,
  "launchType": "FARGATE",
  "networkConfiguration": {
    "awsvpcConfiguration": {
      "subnets": ["subnet-12345", "subnet-67890"],
      "securityGroups": ["sg-12345"],
      "assignPublicIp": "ENABLED"
    }
  },
  "loadBalancers": [
    {
      "targetGroupArn": "arn:aws:elasticloadbalancing:us-east-1:<account-id>:targetgroup/fraud-detection-tg/12345",
      "containerName": "fraud-detection-api",
      "containerPort": 8000
    }
  ],
  "healthCheckGracePeriodSeconds": 120
}
```

### 5. Auto Scaling Configuration

```json
{
  "scalableDimension": "ecs:service:DesiredCount",
  "serviceNamespace": "ecs",
  "resourceId": "service/fraud-detection-cluster/fraud-detection-service",
  "minCapacity": 2,
  "maxCapacity": 10,
  "targetTrackingScalingPolicies": [
    {
      "targetValue": 70.0,
      "predefinedMetricSpecification": {
        "predefinedMetricType": "ECSServiceAverageCPUUtilization"
      },
      "scaleOutCooldown": 300,
      "scaleInCooldown": 300
    }
  ]
}
```

### 6. Deployment Automation

```bash
#!/bin/bash
# deployment/aws/deploy.sh

set -e

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGION="us-east-1"
IMAGE_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/fraud-detection:latest"

echo "Building and pushing Docker image..."
docker build -f deployment/docker/Dockerfile.prod -t fraud-detection:latest .
docker tag fraud-detection:latest $IMAGE_URI

# Login to ECR
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $IMAGE_URI

# Push image
docker push $IMAGE_URI

echo "Updating ECS service..."
aws ecs update-service \
  --cluster fraud-detection-cluster \
  --service fraud-detection-service \
  --force-new-deployment

echo "Waiting for deployment to complete..."
aws ecs wait services-stable \
  --cluster fraud-detection-cluster \
  --services fraud-detection-service

echo "Deployment completed successfully!"
```

## Kubernetes Deployment

### 1. Kubernetes Manifests

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fraud-detection-api
  labels:
    app: fraud-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: fraud-detection
  template:
    metadata:
      labels:
        app: fraud-detection
    spec:
      containers:
      - name: api
        image: fraud-detection:latest
        ports:
        - containerPort: 8000
        env:
        - name: API_HOST
          value: "0.0.0.0"
        - name: API_PORT
          value: "8000"
        - name: API_KEY
          valueFrom:
            secretKeyRef:
              name: fraud-detection-secret
              key: api-key
        resources:
          requests:
            memory: "2Gi"
            cpu: "500m"
          limits:
            memory: "4Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: fraud-detection-service
spec:
  selector:
    app: fraud-detection
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
```

```bash
# Deploy to Kubernetes
kubectl apply -f k8s/deployment.yaml

# Scale deployment
kubectl scale deployment fraud-detection-api --replicas=5

# Check status
kubectl get pods -l app=fraud-detection
```

## Load Balancer Configuration

### 1. AWS Application Load Balancer

```json
{
  "targetGroups": [
    {
      "name": "fraud-detection-tg",
      "protocol": "HTTP",
      "port": 8000,
      "healthCheckPath": "/health",
      "healthCheckIntervalSeconds": 30,
      "healthyThresholdCount": 2,
      "unhealthyThresholdCount": 3,
      "matcher": {
        "httpCode": "200"
      }
    }
  ],
  "loadBalancer": {
    "name": "fraud-detection-alb",
    "scheme": "internet-facing",
    "type": "application",
    "listeners": [
      {
        "port": 80,
        "protocol": "HTTP",
        "defaultActions": [
          {
            "type": "forward",
            "targetGroupArn": "arn:aws:elasticloadbalancing:..."
          }
        ]
      },
      {
        "port": 443,
        "protocol": "HTTPS",
        "sslPolicy": "ELBSecurityPolicy-TLS-1-2-2017-01",
        "certificates": [
          {
            "certificateArn": "arn:aws:acm:..."
          }
        ]
      }
    ]
  }
}
```

### 2. Nginx Configuration

```nginx
# nginx.conf
upstream fraud_detection_backend {
    server 127.0.0.1:8000;
    server 127.0.0.1:8001;
    server 127.0.0.1:8002;
}

server {
    listen 80;
    server_name api.fraud-detection.com;

    location / {
        proxy_pass http://fraud_detection_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # Health check
        proxy_connect_timeout 5s;
        proxy_send_timeout 10s;
        proxy_read_timeout 30s;
    }

    location /health {
        proxy_pass http://fraud_detection_backend/health;
        access_log off;
    }
}
```

## Monitoring Setup

### 1. Prometheus Configuration

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'fraud-detection-api'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
    scrape_interval: 10s

rule_files:
  - "fraud_detection_rules.yml"

alerting:
  alertmanagers:
    - static_configs:
        - targets:
          - alertmanager:9093
```

### 2. Grafana Dashboard

```json
{
  "dashboard": {
    "title": "Fraud Detection API",
    "panels": [
      {
        "title": "Request Rate",
        "type": "graph",
        "targets": [
          {
            "expr": "rate(fraud_predictions_total[5m])"
          }
        ]
      },
      {
        "title": "Response Time",
        "type": "graph",
        "targets": [
          {
            "expr": "fraud_predictions_duration_seconds"
          }
        ]
      }
    ]
  }
}
```

## Security Configuration

### 1. API Key Management

```bash
# Create API key secret
aws secretsmanager create-secret \
  --name fraud-detection-api-key \
  --description "API key for fraud detection service" \
  --secret-string '{"api_key":"your-secure-api-key-here"}'

# Rotate API key
aws secretsmanager update-secret \
  --secret-id fraud-detection-api-key \
  --secret-string '{"api_key":"new-secure-api-key"}'
```

### 2. Network Security

```json
{
  "securityGroups": [
    {
      "groupName": "fraud-detection-sg",
      "description": "Security group for fraud detection API",
      "ingress": [
        {
          "protocol": "tcp",
          "fromPort": 8000,
          "toPort": 8000,
          "cidrBlocks": ["10.0.0.0/8"]
        },
        {
          "protocol": "tcp",
          "fromPort": 443,
          "toPort": 443,
          "cidrBlocks": ["0.0.0.0/0"]
        }
      ]
    }
  ]
}
```

## Performance Tuning

### 1. Application Configuration

```bash
# Environment variables for production
export API_WORKERS=4
export API_MAX_REQUESTS=1000
export API_TIMEOUT=30
export MODEL_CACHE_SIZE=100MB
export PREDICTION_BATCH_SIZE=100
```

### 2. Resource Requirements

| Environment | CPU | Memory | Storage | Instances |
|-------------|-----|--------|---------|-----------|
| Development | 1 vCPU | 2GB | 20GB | 1 |
| Staging | 2 vCPU | 4GB | 50GB | 2 |
| Production | 4 vCPU | 8GB | 100GB | 3+ |

## Backup and Disaster Recovery

### 1. Model Backup

```bash
# Backup trained models
aws s3 sync ./models s3://fraud-detection-models/backup/$(date +%Y%m%d)

# Automated backup script
#!/bin/bash
DATE=$(date +%Y%m%d_%H%M%S)
tar -czf "model_backup_${DATE}.tar.gz" ./models
aws s3 cp "model_backup_${DATE}.tar.gz" s3://fraud-detection-backups/
```

### 2. Database Backup

```bash
# Backup configuration and logs
kubectl create backup fraud-detection-backup --from=pvc/fraud-detection-data
```

## Troubleshooting

### Common Issues

1. **Memory Issues**
   ```bash
   # Check memory usage
   curl http://localhost:8000/health/detailed
   
   # Increase container memory
   docker run --memory=8g fraud-detection:latest
   ```

2. **Model Loading Failures**
   ```bash
   # Check model files
   ls -la ./models/
   
   # Verify model format
   python -c "import joblib; model = joblib.load('./models/fraud_model.pkl')"
   ```

3. **API Connection Issues**
   ```bash
   # Test connectivity
   curl -v http://localhost:8000/health
   
   # Check logs
   docker logs fraud-detection-api
   ```

### Performance Issues

1. **Slow Predictions**
   - Increase model cache size
   - Use batch processing
   - Optimize feature preprocessing

2. **High Memory Usage**
   - Reduce model cache size
   - Implement model lazy loading
   - Use smaller model variants

3. **Connection Timeouts**
   - Increase timeout values
   - Implement connection pooling
   - Add retry logic

## Deployment Checklist

### Pre-deployment
- [ ] Environment variables configured
- [ ] API keys generated and stored securely
- [ ] Docker images built and tested
- [ ] Database connections verified
- [ ] SSL certificates installed

### Deployment
- [ ] Health checks passing
- [ ] Load balancer configured
- [ ] Auto-scaling policies set
- [ ] Monitoring dashboards created
- [ ] Alerting rules configured

### Post-deployment
- [ ] End-to-end testing completed
- [ ] Performance benchmarks verified
- [ ] Security scanning passed
- [ ] Documentation updated
- [ ] Team training completed

## Support and Maintenance

### Regular Tasks
- **Daily**: Check health dashboards and alerts
- **Weekly**: Review performance metrics and logs
- **Monthly**: Update dependencies and security patches
- **Quarterly**: Capacity planning and cost optimization

### Emergency Procedures
1. **Service Down**: Check health endpoints and logs
2. **High Error Rate**: Scale up instances and check model
3. **Performance Issues**: Monitor metrics and optimize
4. **Security Incident**: Rotate keys and check access logs

For deployment support, contact the DevOps team or check the monitoring dashboard for real-time system status.