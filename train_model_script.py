
import pandas as pd
import logging
from src.models.fraud_detector import FraudDetector
from src.utils.config import Config
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_and_evaluate():
    config = Config()
    
    # Path to data
    data_path = config.data_dir / "raw" / "creditcard.csv"
    if not data_path.exists():
        logger.error(f"Dataset not found at {data_path}")
        return
    
    logger.info("Loading data...")
    # Load full dataset - it's around 150MB, pandas handles this easily on modern machines
    df = pd.read_csv(data_path)
    
    logger.info(f"Data loaded: {df.shape}")
    
    # Initialize detector
    detector = FraudDetector(config)
    
    # Train
    logger.info("Training model...")
    metrics = detector.train(df)
    
    logger.info("Training complete. Metrics:")
    print("\n--- MODEL METRICS ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        logger.info(f"{k}: {v:.4f}")
    print("---------------------")
        
    # Save model
    detector.save_model()
    logger.info("Model saved.")

if __name__ == "__main__":
    train_and_evaluate()
