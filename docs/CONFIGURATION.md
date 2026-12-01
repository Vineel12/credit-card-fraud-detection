# ⚙️ Configuration Guide

## Overview

The Fraud Detection API uses environment-based configuration following the 12-factor app methodology. All configuration is managed through environment variables and can be overridden for different deployment environments.

## Configuration Structure

Configuration is centrally managed in `src/utils/config.py` using Pydantic for type safety and validation.

## Environment Variables

### Core API Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `"0.0.0.0"` | Host address to bind the API server |
| `API_PORT` | `8000` | Port number for the API server |
| `API_TITLE` | `"Fraud Detection API"` | API title for documentation |
| `API_VERSION` | `"1.0.0"` | API version |
| `DEBUG` | `False` | Enable debug mode (development only) |
| `WORKERS` | `1` | Number of worker processes |

```bash
# Example API configuration
export API_HOST=0.0.0.0
export API_PORT=8000
export DEBUG=false
export WORKERS=4
```

### Security Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | `None` | Required API key for authentication |
| `SECRET_KEY` | `None` | Secret key for session management |
| `ALLOWED_HOSTS` | `["*"]` | List of allowed host headers |
| `CORS_ORIGINS` | `["*"]` | CORS allowed origins |
| `RATE_LIMIT_PER_MINUTE` | `100` | API rate limit per minute |

```bash
# Example security configuration
export API_KEY="your-secure-api-key-here"
export SECRET_KEY="your-secret-key-for-sessions"
export ALLOWED_HOSTS="api.fraud-detection.com,localhost"
export CORS_ORIGINS="https://app.fraud-detection.com"
export RATE_LIMIT_PER_MINUTE=100
```

### Model Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `"./models"` | Path to model files |
| `MODEL_NAME` | `"fraud_model.pkl"` | Model filename |
| `SCALER_NAME` | `"scaler.pkl"` | Feature scaler filename |
| `MODEL_CACHE_SIZE` | `100` | Model cache size in MB |
| `PREDICTION_THRESHOLD` | `0.5` | Fraud prediction threshold |
| `RETRAIN_INTERVAL_HOURS` | `24` | Auto-retrain interval |

```bash
# Example model configuration
export MODEL_PATH="/app/models"
export MODEL_NAME="fraud_model_v2.pkl"
export PREDICTION_THRESHOLD=0.45
export RETRAIN_INTERVAL_HOURS=12
```

### Database Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `None` | Database connection string |
| `DB_POOL_SIZE` | `10` | Connection pool size |
| `DB_MAX_OVERFLOW` | `20` | Maximum overflow connections |
| `DB_ECHO` | `False` | Enable SQL query logging |

```bash
# Example database configuration
export DATABASE_URL="postgresql://user:***REMOVED***@localhost:5432/fraud_detection"
export DB_POOL_SIZE=20
export DB_MAX_OVERFLOW=40
export DB_ECHO=false
```

### Logging Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `"INFO"` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `LOG_FORMAT` | `"json"` | Log format (json, text) |
| `LOG_FILE` | `None` | Log file path (stdout if None) |
| `AUDIT_LOG_ENABLED` | `True` | Enable audit logging |

```bash
# Example logging configuration
export LOG_LEVEL=INFO
export LOG_FORMAT=json
export LOG_FILE="/app/logs/fraud_detection.log"
export AUDIT_LOG_ENABLED=true
```

### Monitoring Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `PROMETHEUS_ENABLED` | `True` | Enable Prometheus metrics |
| `METRICS_PORT` | `9090` | Metrics server port |
| `HEALTH_CHECK_INTERVAL` | `30` | Health check interval (seconds) |
| `PERFORMANCE_MONITORING` | `True` | Enable performance monitoring |

```bash
# Example monitoring configuration
export PROMETHEUS_ENABLED=true
export METRICS_PORT=9090
export HEALTH_CHECK_INTERVAL=30
export PERFORMANCE_MONITORING=true
```

### AWS Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `AWS_REGION` | `"us-east-1"` | AWS region |
| `AWS_ACCESS_KEY_ID` | `None` | AWS access key |
| `AWS_SECRET_ACCESS_KEY` | `None` | AWS secret key |
| `S3_BUCKET_NAME` | `None` | S3 bucket for model storage |
| `CLOUDWATCH_LOG_GROUP` | `None` | CloudWatch log group |

```bash
# Example AWS configuration
export AWS_REGION=us-east-1
export S3_BUCKET_NAME=fraud-detection-models
export CLOUDWATCH_LOG_GROUP=/aws/ecs/fraud-detection
```

## Environment-Specific Configurations

### Development Environment

```bash
# .env.development
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=true
LOG_LEVEL=DEBUG
API_KEY=dev-api-key-123
PROMETHEUS_ENABLED=false
DATABASE_URL=sqlite:///./fraud_detection_dev.db
MODEL_CACHE_SIZE=50
WORKERS=1
```

### Staging Environment

```bash
# .env.staging
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
LOG_LEVEL=INFO
API_KEY=staging-api-key-secure
PROMETHEUS_ENABLED=true
DATABASE_URL=postgresql://user:***REMOVED***@staging-db:5432/fraud_detection
MODEL_CACHE_SIZE=100
WORKERS=2
RATE_LIMIT_PER_MINUTE=50
```

### Production Environment

```bash
# .env.production
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
LOG_LEVEL=WARNING
API_KEY=${FRAUD_DETECTION_API_KEY}  # From secrets manager
PROMETHEUS_ENABLED=true
DATABASE_URL=${DATABASE_URL}  # From secrets manager
MODEL_CACHE_SIZE=200
WORKERS=4
RATE_LIMIT_PER_MINUTE=100
HEALTH_CHECK_INTERVAL=15
RETRAIN_INTERVAL_HOURS=24
CORS_ORIGINS=https://app.fraud-detection.com
ALLOWED_HOSTS=api.fraud-detection.com
```

## Configuration Loading

### Priority Order

The system loads configuration in the following priority order:

1. **Environment variables** (highest priority)
2. **`.env` file** in the current directory
3. **Default values** defined in the configuration class

### Example Configuration Class

```python
# src/utils/config.py
from pydantic import BaseSettings
from typing import List, Optional

class Settings(BaseSettings):
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_title: str = "Fraud Detection API"
    api_version: str = "1.0.0"
    debug: bool = False
    workers: int = 1
    
    # Security
    api_key: Optional[str] = None
    secret_key: Optional[str] = None
    allowed_hosts: List[str] = ["*"]
    cors_origins: List[str] = ["*"]
    rate_limit_per_minute: int = 100
    
    # Model Configuration
    model_path: str = "./models"
    model_name: str = "fraud_model.pkl"
    scaler_name: str = "scaler.pkl"
    prediction_threshold: float = 0.5
    model_cache_size: int = 100
    retrain_interval_hours: int = 24
    
    # Database
    database_url: Optional[str] = None
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"
    log_file: Optional[str] = None
    audit_log_enabled: bool = True
    
    # Monitoring
    prometheus_enabled: bool = True
    metrics_port: int = 9090
    health_check_interval: int = 30
    performance_monitoring: bool = True
    
    # AWS
    aws_region: str = "us-east-1"
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    s3_bucket_name: Optional[str] = None
    cloudwatch_log_group: Optional[str] = None
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()
```

## Docker Configuration

### Environment Variables in Dockerfile

```dockerfile
# deployment/docker/Dockerfile.prod
FROM python:3.10-slim

# Set environment defaults
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV DEBUG=false
ENV LOG_LEVEL=INFO
ENV WORKERS=4

# Copy application
COPY . /app
WORKDIR /app

# Install dependencies
RUN pip install -r requirements.txt

# Expose port
EXPOSE 8000

# Start application
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose Configuration

```yaml
# docker-compose.yml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "${API_PORT:-8000}:8000"
    environment:
      - API_HOST=${API_HOST:-0.0.0.0}
      - API_PORT=${API_PORT:-8000}
      - DEBUG=${DEBUG:-false}
      - LOG_LEVEL=${LOG_LEVEL:-INFO}
      - API_KEY=${API_KEY}
      - DATABASE_URL=${DATABASE_URL}
      - PROMETHEUS_ENABLED=${PROMETHEUS_ENABLED:-true}
    env_file:
      - .env
    volumes:
      - ./models:/app/models
      - ./logs:/app/logs
    restart: unless-stopped
    
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus/fraud_detection_rules.yml:/etc/prometheus/rules.yml
    restart: unless-stopped
```

## Kubernetes Configuration

### ConfigMap

```yaml
# k8s/configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: fraud-detection-config
data:
  API_HOST: "0.0.0.0"
  API_PORT: "8000"
  DEBUG: "false"
  LOG_LEVEL: "INFO"
  WORKERS: "4"
  PROMETHEUS_ENABLED: "true"
  MODEL_CACHE_SIZE: "200"
  PREDICTION_THRESHOLD: "0.5"
  RETRAIN_INTERVAL_HOURS: "24"
```

### Secret

```yaml
# k8s/secret.yaml
apiVersion: v1
kind: Secret
metadata:
  name: fraud-detection-secret
type: Opaque
data:
  api-key: <base64-encoded-api-key>
  database-url: <base64-encoded-database-url>
  secret-key: <base64-encoded-secret-key>
```

### Deployment with Configuration

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fraud-detection-api
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: api
        image: fraud-detection:latest
        envFrom:
        - configMapRef:
            name: fraud-detection-config
        env:
        - name: API_KEY
          valueFrom:
            secretKeyRef:
              name: fraud-detection-secret
              key: api-key
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: fraud-detection-secret
              key: database-url
```

## AWS ECS Configuration

### Task Definition with Environment

```json
{
  "family": "fraud-detection-task",
  "containerDefinitions": [
    {
      "name": "fraud-detection-api",
      "image": "fraud-detection:latest",
      "environment": [
        {"name": "API_HOST", "value": "0.0.0.0"},
        {"name": "API_PORT", "value": "8000"},
        {"name": "DEBUG", "value": "false"},
        {"name": "LOG_LEVEL", "value": "INFO"},
        {"name": "WORKERS", "value": "4"},
        {"name": "PROMETHEUS_ENABLED", "value": "true"}
      ],
      "secrets": [
        {
          "name": "API_KEY",
          "valueFrom": "arn:aws:secretsmanager:us-east-1:123456789012:secret:fraud-detection-api-key"
        },
        {
          "name": "DATABASE_URL",
          "valueFrom": "arn:aws:secretsmanager:us-east-1:123456789012:secret:fraud-detection-db-url"
        }
      ]
    }
  ]
}
```

## Configuration Validation

### Startup Validation

The application validates configuration at startup:

```python
# Example validation in main.py
from src.utils.config import settings

def validate_config():
    """Validate required configuration settings."""
    errors = []
    
    # Required settings
    if not settings.api_key:
        errors.append("API_KEY is required")
    
    if settings.prediction_threshold < 0 or settings.prediction_threshold > 1:
        errors.append("PREDICTION_THRESHOLD must be between 0 and 1")
    
    if settings.workers < 1:
        errors.append("WORKERS must be at least 1")
    
    if errors:
        raise ValueError(f"Configuration errors: {', '.join(errors)}")

# Call during application startup
validate_config()
```

### Health Check Configuration

The health check endpoint validates configuration:

```python
# Example health check
@app.get("/health/config")
async def health_config():
    """Return configuration status."""
    return {
        "api_version": settings.api_version,
        "model_loaded": os.path.exists(f"{settings.model_path}/{settings.model_name}"),
        "database_connected": await check_database_connection(),
        "prometheus_enabled": settings.prometheus_enabled,
        "debug_mode": settings.debug
    }
```

## Security Best Practices

### Sensitive Data

Never store sensitive data in code or configuration files:

```bash
# ❌ Bad - hardcoded secrets
export API_KEY="hardcoded-key-123"

# ✅ Good - reference to secret store
export API_KEY_SECRET_ARN="arn:aws:secretsmanager:..."
```

### Environment Separation

Use different configurations for different environments:

```bash
# Development
export ENV=development
export DEBUG=true
export LOG_LEVEL=DEBUG

# Production
export ENV=production
export DEBUG=false
export LOG_LEVEL=WARNING
```

### Configuration Encryption

For highly sensitive environments, encrypt configuration:

```bash
# Encrypt configuration file
gpg --symmetric --cipher-algo AES256 .env.production

# Decrypt at runtime
gpg --decrypt .env.production.gpg > .env
```

## Configuration Monitoring

### Configuration Changes

Track configuration changes in logs:

```python
import logging

logger = logging.getLogger(__name__)

def log_configuration():
    """Log current configuration (excluding secrets)."""
    config_summary = {
        "api_version": settings.api_version,
        "debug": settings.debug,
        "workers": settings.workers,
        "log_level": settings.log_level,
        "prometheus_enabled": settings.prometheus_enabled
    }
    logger.info("Configuration loaded", extra={"config": config_summary})
```

### Configuration Drift Detection

Monitor for configuration drift:

```python
def detect_config_drift():
    """Detect configuration changes at runtime."""
    current_config = Settings()
    if current_config != global_settings:
        logger.warning("Configuration drift detected")
        return True
    return False
```

## Troubleshooting Configuration

### Common Issues

1. **Environment Variable Not Found**
   ```bash
   # Check if variable is set
   echo $API_KEY
   
   # List all environment variables
   env | grep FRAUD
   ```

2. **Invalid Configuration Values**
   ```python
   # Validate configuration
   from src.utils.config import settings
   print(settings.dict())
   ```

3. **Configuration File Not Found**
   ```bash
   # Check for .env file
   ls -la .env*
   
   # Verify file permissions
   ls -l .env
   ```

### Debug Configuration

Enable debug mode to see configuration details:

```bash
export DEBUG=true
export LOG_LEVEL=DEBUG
python -m uvicorn src.api.main:app --reload
```

### Configuration Testing

Test configuration in different environments:

```python
# test_config.py
import pytest
from src.utils.config import Settings

def test_development_config():
    """Test development configuration."""
    settings = Settings(
        debug=True,
        log_level="DEBUG",
        api_key="test-key"
    )
    assert settings.debug is True
    assert settings.log_level == "DEBUG"

def test_production_config():
    """Test production configuration."""
    settings = Settings(
        debug=False,
        log_level="WARNING",
        workers=4
    )
    assert settings.debug is False
    assert settings.workers == 4
```

For configuration support, check the application logs or contact the development team with specific configuration questions.