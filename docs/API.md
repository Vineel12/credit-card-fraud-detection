# 🔌 API Documentation

## Overview

The Fraud Detection API provides real-time transaction analysis with machine learning-powered fraud detection. All endpoints return JSON responses and support standard HTTP status codes.

## Base URL

```
http://localhost:8000  # Development
https://api.fraud-detection.com  # Production
```

## Authentication

API requests require authentication using an API key in the header:

```bash
curl -H "X-API-Key: your-api-key-here" \
     -H "Content-Type: application/json" \
     http://localhost:8000/health
```

## Core Endpoints

### 1. Single Transaction Prediction

**POST /predict**

Analyze a single transaction for fraud probability.

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -H "X-API-Key: your-api-key" \
     -d '{
       "features": [1.2, -0.5, 0.8, 1.1, -0.3, ...]
     }'
```

**Request Body:**
```json
{
  "features": [float, float, ...],  // 30 features (V1-V28, Amount, Time)
  "transaction_id": "string"        // Optional transaction identifier
}
```

**Response:**
```json
{
  "fraud_probability": 0.15,
  "is_fraud": false,
  "confidence": 0.85,
  "prediction_time_ms": 45,
  "transaction_id": "txn_123",
  "timestamp": "2024-01-01T12:00:00Z"
}
```

### 2. Batch Transaction Processing

**POST /predict/batch**

Process multiple transactions efficiently.

```bash
curl -X POST "http://localhost:8000/predict/batch" \
     -H "Content-Type: application/json" \
     -H "X-API-Key: your-api-key" \
     -d '{
       "transactions": [
         {"features": [1.2, -0.5, ...], "id": "txn_1"},
         {"features": [0.8, 1.1, ...], "id": "txn_2"}
       ]
     }'
```

**Request Body:**
```json
{
  "transactions": [
    {
      "features": [float, float, ...],
      "id": "string"
    }
  ],
  "return_explanations": false  // Optional: include SHAP explanations
}
```

**Response:**
```json
{
  "predictions": [
    {
      "id": "txn_1",
      "fraud_probability": 0.15,
      "is_fraud": false,
      "confidence": 0.85
    }
  ],
  "total_processed": 2,
  "processing_time_ms": 120,
  "timestamp": "2024-01-01T12:00:00Z"
}
```

### 3. Model Explanations

**POST /explain**

Get SHAP explanations for predictions to understand model decisions.

```bash
curl -X POST "http://localhost:8000/explain" \
     -H "Content-Type: application/json" \
     -H "X-API-Key: your-api-key" \
     -d '{
       "features": [1.2, -0.5, 0.8, ...],
       "explanation_type": "local"
     }'
```

**Request Body:**
```json
{
  "features": [float, float, ...],
  "explanation_type": "local",     // "local" or "global"
  "top_features": 10               // Number of top features to return
}
```

**Response:**
```json
{
  "prediction": {
    "fraud_probability": 0.15,
    "is_fraud": false
  },
  "explanation": {
    "feature_importance": [
      {"feature": "V14", "importance": 0.25, "value": 1.2},
      {"feature": "Amount", "importance": 0.18, "value": 149.62}
    ],
    "base_value": 0.001727,
    "explanation_type": "local"
  },
  "timestamp": "2024-01-01T12:00:00Z"
}
```

### 4. Model Training

**POST /train**

Retrain the model with new data.

```bash
curl -X POST "http://localhost:8000/train" \
     -H "Content-Type: application/json" \
     -H "X-API-Key: your-api-key" \
     -d '{
       "data_source": "s3://bucket/new-data.csv",
       "retrain_type": "incremental"
     }'
```

## Management Endpoints

### 1. Health Checks

**GET /health**

Basic health status check.

```bash
curl "http://localhost:8000/health"
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00Z",
  "version": "1.0.0"
}
```

**GET /health/detailed**

Comprehensive health diagnostics.

```bash
curl "http://localhost:8000/health/detailed"
```

**Response:**
```json
{
  "status": "healthy",
  "components": {
    "api": {"status": "healthy", "response_time_ms": 5},
    "model": {"status": "healthy", "last_trained": "2024-01-01T10:00:00Z"},
    "database": {"status": "healthy", "connection_pool": "5/10"}
  },
  "system": {
    "cpu_usage": 15.5,
    "memory_usage": 60.2,
    "disk_usage": 45.0
  },
  "timestamp": "2024-01-01T12:00:00Z"
}
```

### 2. Model Information

**GET /model/info**

Get model metadata and information.

```bash
curl "http://localhost:8000/model/info"
```

**Response:**
```json
{
  "model_type": "XGBoost",
  "version": "1.0.0",
  "trained_at": "2024-01-01T10:00:00Z",
  "training_data": {
    "total_samples": 284807,
    "fraud_rate": 0.001727,
    "features": 30
  },
  "performance": {
    "roc_auc": 0.992,
    "precision": 0.854,
    "recall": 0.887,
    "f1_score": 0.870
  }
}
```

**GET /model/performance**

Get detailed model performance metrics.

```bash
curl "http://localhost:8000/model/performance"
```

### 3. Metrics

**GET /metrics**

Prometheus-compatible metrics for monitoring.

```bash
curl "http://localhost:8000/metrics"
```

**Response:**
```
# HELP fraud_predictions_total Total number of fraud predictions
# TYPE fraud_predictions_total counter
fraud_predictions_total 1245

# HELP fraud_predictions_duration_seconds Time spent on predictions
# TYPE fraud_predictions_duration_seconds histogram
fraud_predictions_duration_seconds_bucket{le="0.1"} 1200
fraud_predictions_duration_seconds_bucket{le="0.5"} 1245
```

## Response Status Codes

| Code | Description |
|------|-------------|
| 200  | Success |
| 400  | Bad Request - Invalid input |
| 401  | Unauthorized - Invalid API key |
| 422  | Validation Error - Invalid data format |
| 429  | Too Many Requests - Rate limit exceeded |
| 500  | Internal Server Error |
| 503  | Service Unavailable - Model not ready |

## Error Response Format

```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Features array must contain exactly 30 values",
    "details": {
      "received_features": 28,
      "expected_features": 30
    }
  },
  "timestamp": "2024-01-01T12:00:00Z",
  "request_id": "req_123456"
}
```

## Rate Limiting

API requests are limited to:
- **100 requests/minute** for single predictions
- **20 requests/minute** for batch predictions
- **10 requests/minute** for model training

Rate limit headers are included in responses:
```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1640995200
```

## Feature Format

The API expects 30 features in the following order:

| Index | Feature | Description |
|-------|---------|-------------|
| 0-27  | V1-V28  | PCA-transformed features |
| 28    | Amount  | Transaction amount |
| 29    | Time    | Time since first transaction |

## SDK Examples

### Python SDK

```python
import requests

class FraudDetectionClient:
    def __init__(self, base_url, api_key):
        self.base_url = base_url
        self.headers = {
            "X-API-Key": api_key,
            "Content-Type": "application/json"
        }
    
    def predict(self, features, transaction_id=None):
        data = {"features": features}
        if transaction_id:
            data["transaction_id"] = transaction_id
            
        response = requests.post(
            f"{self.base_url}/predict",
            json=data,
            headers=self.headers
        )
        return response.json()

# Usage
client = FraudDetectionClient("http://localhost:8000", "your-api-key")
result = client.predict([1.2, -0.5, 0.8, ...])
print(f"Fraud probability: {result['fraud_probability']}")
```

### JavaScript SDK

```javascript
class FraudDetectionClient {
  constructor(baseUrl, apiKey) {
    this.baseUrl = baseUrl;
    this.apiKey = apiKey;
  }

  async predict(features, transactionId = null) {
    const data = { features };
    if (transactionId) data.transaction_id = transactionId;

    const response = await fetch(`${this.baseUrl}/predict`, {
      method: 'POST',
      headers: {
        'X-API-Key': this.apiKey,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(data)
    });

    return response.json();
  }
}

// Usage
const client = new FraudDetectionClient('http://localhost:8000', 'your-api-key');
const result = await client.predict([1.2, -0.5, 0.8, ...]);
console.log(`Fraud probability: ${result.fraud_probability}`);
```

## Best Practices

### Performance
- Use batch endpoints for multiple transactions
- Cache model info/performance data
- Implement request retries with exponential backoff
- Monitor response times and adjust timeouts

### Security
- Store API keys securely (environment variables)
- Use HTTPS in production
- Implement request signing for sensitive data
- Regularly rotate API keys

### Error Handling
- Always check status codes
- Implement proper error handling for rate limits
- Log errors for debugging
- Provide user-friendly error messages

### Monitoring
- Track prediction accuracy over time
- Monitor API response times
- Set up alerts for error rates
- Track business metrics (fraud detection rate)

## Support

For API support:
- Check the health endpoints for system status
- Review error messages for specific issues
- Contact support with request IDs for faster resolution
- Check the monitoring dashboard for system metrics