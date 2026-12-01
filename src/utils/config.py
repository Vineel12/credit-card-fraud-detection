"""Configuration management for Fraud Detection System."""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import json


class Config:
    """Configuration class for the fraud detection system."""
    
    def __init__(self):
        """Initialize configuration with environment variables and defaults."""
        self.base_dir = Path(__file__).parent.parent.parent
        self.data_dir = self.base_dir / "data"
        self.models_dir = self.base_dir / "models"
        self.logs_dir = self.base_dir / "logs"
        
        # Ensure directories exist
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        
        # API Configuration
        self.api_host = os.getenv("API_HOST", "0.0.0.0")
        self.api_port = int(os.getenv("API_PORT", 8000))
        self.api_workers = int(os.getenv("API_WORKERS", 1))
        self.api_debug = os.getenv("API_DEBUG", "false").lower() == "true"
        
        # Model Configuration
        self.model_name = os.getenv("MODEL_NAME", "xgboost_fraud_detector")
        self.model_version = os.getenv("MODEL_VERSION", "v2.0")
        self.random_state = int(os.getenv("RANDOM_STATE", 42))
        self.test_size = float(os.getenv("TEST_SIZE", 0.2))
        # Validation split: early stopping + threshold choice (train gets the rest)
        self.val_size = float(os.getenv("VAL_SIZE", 0.2))
        
        # Feature Engineering
        self.feature_columns = [
            'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
            'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
            'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount'
        ]
        self.target_column = "Class"
        
        # Database Configuration
        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_port = int(os.getenv("DB_PORT", 5432))
        self.db_name = os.getenv("DB_NAME", "fraud_detection")
        self.db_user = os.getenv("DB_USER", "postgres")
        self.db_password = os.getenv("DB_PASSWORD", "***REMOVED***")
        
        # Kafka Configuration
        self.kafka_bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        self.kafka_topic_transactions = os.getenv("KAFKA_TOPIC_TRANSACTIONS", "transactions")
        self.kafka_topic_alerts = os.getenv("KAFKA_TOPIC_ALERTS", "fraud_alerts")
        self.kafka_consumer_group = os.getenv("KAFKA_CONSUMER_GROUP", "fraud_detection_group")
        
        # Monitoring Configuration
        self.prometheus_port = int(os.getenv("PROMETHEUS_PORT", 8001))
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.enable_metrics = os.getenv("ENABLE_METRICS", "true").lower() == "true"
        
        # Security Configuration
        self.enable_auth = os.getenv("ENABLE_AUTH", "false").lower() == "true"
        self.api_key = os.getenv("API_KEY", "your-secret-api-key")
        self.enable_https = os.getenv("ENABLE_HTTPS", "false").lower() == "true"
        self.cert_file = os.getenv("CERT_FILE", "certs/cert.pem")
        self.key_file = os.getenv("KEY_FILE", "certs/key.pem")
        
        # Encryption Configuration
        self.encryption_key_file = os.getenv("ENCRYPTION_KEY_FILE", "encryption.key")
        self.enable_encryption = os.getenv("ENABLE_ENCRYPTION", "true").lower() == "true"
        
        # Model Performance Thresholds
        # Optional override. When unset (None) the threshold saved with the
        # model is used - see FraudDetector._resolve_threshold.
        threshold_env = os.getenv("FRAUD_THRESHOLD")
        self.fraud_threshold: Optional[float] = float(threshold_env) if threshold_env else None
        self.confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", 0.8))
        self.drift_threshold = float(os.getenv("DRIFT_THRESHOLD", 0.1))
        
        # AWS Configuration
        self.aws_region = os.getenv("AWS_REGION", "us-east-1")
        self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.s3_bucket = os.getenv("S3_BUCKET", "fraud-detection-models")
        
    @property
    def database_url(self) -> str:
        """Get database connection URL."""
        return f"postgresql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
    
    @property
    def model_path(self) -> Path:
        """Get model file path."""
        return self.models_dir / f"{self.model_name}_{self.model_version}.joblib"
    
    @property
    def scaler_path(self) -> Path:
        """Get scaler file path."""
        return self.models_dir / f"scaler_{self.model_version}.joblib"
    
    @property
    def explainer_path(self) -> Path:
        """Get SHAP explainer file path."""
        return self.models_dir / f"explainer_{self.model_version}.joblib"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        config_dict = {}
        for attr in dir(self):
            if not attr.startswith('_') and not callable(getattr(self, attr)):
                value = getattr(self, attr)
                if isinstance(value, Path):
                    value = str(value)
                config_dict[attr] = value
        return config_dict
    
    def save_config(self, file_path: Optional[str] = None) -> None:
        """Save configuration to JSON file."""
        if file_path is None:
            file_path = self.base_dir / "config.json"
        
        with open(file_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    def load_config(self, file_path: str) -> None:
        """Load configuration from JSON file."""
        with open(file_path, 'r') as f:
            config_data = json.load(f)
        
        for key, value in config_data.items():
            if hasattr(self, key):
                setattr(self, key, value)


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config


def setup_logging(config: Config) -> logging.Logger:
    """Setup logging configuration."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_level = getattr(logging, config.log_level.upper())
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.logs_dir / "fraud_detection.log")
        ]
    )
    
    # Create logger for this module
    logger = logging.getLogger("fraud_detection")
    logger.setLevel(log_level)
    
    return logger