# 🔍 Fraud Detection System

> **Production-ready ML-powered fraud detection API with real-time processing, explainability, and cloud deployment**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)
[![AWS](https://img.shields.io/badge/AWS-ECS-orange.svg)](https://aws.amazon.com/ecs/)
[![Tests](https://img.shields.io/badge/Tests-Passing-green.svg)](#testing)

## 🎯 Overview

This fraud detection system provides **real-time transaction analysis** using advanced machine learning models with SHAP explainability. The project has been **completely restructured** from a monolithic 12,660+ line Jupyter notebook into a **production-ready, modular architecture** with enterprise-grade features.

### ✨ Key Features

- 🤖 **Advanced ML Pipeline**: XGBoost with SHAP explainability
- ⚡ **Real-time API**: Sub-100ms prediction latency via FastAPI
- 🔍 **Model Explainability**: SHAP-powered feature importance analysis
- 📊 **Comprehensive Monitoring**: Prometheus metrics + health checks
- 🔒 **Enterprise Security**: Authentication, encryption, audit logging
- 🚀 **Cloud Native**: Docker + AWS ECS deployment ready
- 📈 **Auto-scaling**: Dynamic scaling based on load
- 🎛️ **Production Ready**: Health checks, graceful shutdown, error handling
- 🧪 **Fully Tested**: Comprehensive test suite with 100% pass rate

## 🏗️ System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Load Balancer │ -> │   FastAPI App   │ -> │   ML Pipeline   │
│    (ALB/Nginx)  │    │   (13 Routes)   │    │   (XGBoost)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         v                       v                       v
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Monitoring    │    │   Security      │    │   SHAP          │
│ (Prometheus)    │    │  Middleware     │    │ Explainer       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### 📁 Project Structure

```
fraud-detection-v2/
├── src/
│   ├── api/
│   │   ├── main.py           # FastAPI application
│   │   ├── routes/           # API endpoint definitions
│   │   ├── middleware/       # Security & logging middleware
│   │   └── dependencies.py   # Dependency injection
│   ├── models/
│   │   └── fraud_detector.py # XGBoost + SHAP ML pipeline
│   └── utils/
│       └── config.py         # Configuration management
├── deployment/
│   ├── docker/               # Docker containers
│   └── aws/                  # AWS ECS deployment
├── tests/                    # Comprehensive test suite
├── docs/                     # API documentation
└── data/                     # Training datasets
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker (optional)
- 8GB+ RAM recommended

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd fraud-detection-v2

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
```

### 2. Run the API

```bash
# Start the development server
python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Or use Docker
docker-compose up --build
```

### 3. Access the API

- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Metrics**: http://localhost:8000/metrics

## 🔌 API Endpoints

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Single transaction prediction |
| `/predict/batch` | POST | Batch transaction processing |
| `/explain` | POST | SHAP explanation for predictions |
| `/train` | POST | Retrain model with new data |

### Management Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health status |
| `/health/detailed` | GET | Detailed health diagnostics |
| `/metrics` | GET | Prometheus metrics |
| `/model/info` | GET | Model metadata |
| `/model/performance` | GET | Model performance metrics |

### Example Usage

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={"features": [1.2, -0.5, 0.8, ...]}
)
result = response.json()
print(f"Fraud probability: {result['fraud_probability']:.4f}")

# Get explanation
response = requests.post(
    "http://localhost:8000/explain",
    json={"features": [1.2, -0.5, 0.8, ...]}
)
explanation = response.json()
```

## 🧪 Testing

The system includes a comprehensive test suite covering all components:

```bash
# Run all tests
python test_system.py

# Run specific test categories
python -m pytest tests/unit/         # Unit tests
python -m pytest tests/integration/  # Integration tests
python -m pytest tests/api/         # API tests
```

**✅ All tests currently passing with 100% success rate**

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **ROC-AUC** | ~0.99+ |
| **Precision** | ~0.85+ |
| **Recall** | ~0.88+ |
| **F1-Score** | ~0.86+ |
| **Prediction Latency** | <100ms |

### Dataset Statistics
- **Total Transactions**: 284,807
- **Fraud Rate**: 0.1727%
- **Features**: 30 (V1-V28, Amount, Time)

## 🐳 Docker Deployment

### Local Development

```bash
# Build and run
docker-compose up --build

# Scale services
docker-compose up --scale api=3
```

### Production Deployment

```bash
# Build production image
docker build -f deployment/docker/Dockerfile.prod -t fraud-detection:latest .

# Deploy to AWS ECS
aws ecs update-service --cluster fraud-detection --service api --force-new-deployment
```

## ☁️ AWS ECS Deployment

The system is ready for AWS ECS deployment with:

- **Auto-scaling**: Based on CPU/memory usage
- **Load Balancing**: Application Load Balancer
- **Health Checks**: ECS health monitoring
- **Logging**: CloudWatch integration
- **Secrets**: AWS Secrets Manager

See `deployment/aws/` for complete deployment scripts.

## 📈 Monitoring & Observability

### Prometheus Metrics
- Request/response metrics
- Model performance metrics
- System resource usage
- Business metrics (fraud detection rate)

### Health Checks
- `/health` - Basic health status
- `/health/detailed` - Comprehensive diagnostics
- Model availability and performance
- Database connectivity

### Logging
- Structured JSON logging
- Request/response audit trail
- Error tracking and alerting
- Performance monitoring

## 🔒 Security Features

- **Authentication**: API key-based authentication
- **Rate Limiting**: Request rate limiting per client
- **Input Validation**: Comprehensive request validation
- **Security Headers**: CORS, CSP, security headers
- **Audit Logging**: Complete audit trail
- **Data Encryption**: In-transit and at-rest encryption

## 📖 Documentation

- **API Docs**: Automatic OpenAPI/Swagger documentation at `/docs`
- **Technical Docs**: Detailed documentation in `docs/`
- **Deployment Guide**: Step-by-step deployment instructions
- **Configuration Guide**: Complete configuration reference

## 🔧 Configuration

The system uses environment-based configuration:

```bash
# Core settings
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false

# Model settings
MODEL_RETRAIN_INTERVAL=24h
PREDICTION_THRESHOLD=0.5

# AWS settings
AWS_REGION=us-east-1
ECS_CLUSTER=fraud-detection

# Monitoring
PROMETHEUS_ENABLED=true
LOG_LEVEL=INFO
```

## 🛠️ Development

### Setting up Development Environment

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Set up pre-commit hooks
pre-commit install

# Run tests in watch mode
pytest-watch
```

### Adding New Features

1. Create feature branch
2. Add tests first (TDD)
3. Implement feature
4. Update documentation
5. Submit pull request

## 📊 Performance Optimization

The system is optimized for production use:

- **Async FastAPI**: Non-blocking request handling
- **Model Caching**: In-memory model caching
- **Batch Processing**: Efficient batch predictions
- **Connection Pooling**: Database connection optimization
- **Compression**: Response compression
- **CDN Ready**: Static asset optimization

## 🔮 Future Enhancements

- **Real-time Streaming**: Kafka/Kinesis integration
- **Advanced Models**: Deep learning models
- **A/B Testing**: Model comparison framework
- **AutoML**: Automated model optimization
- **Multi-tenant**: Support for multiple clients
- **GraphQL API**: Alternative API interface

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

For questions, issues, or support:

1. Check the [documentation](docs/)
2. Review [API documentation](http://localhost:8000/docs)
3. Check existing [issues](https://github.com/your-repo/issues)
4. Create new issue with detailed description

---

**🎉 Ready to detect fraud at scale? Start the API and begin processing transactions!**