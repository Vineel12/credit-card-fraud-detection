
import pandas as pd
import numpy as np
import logging
import time
from src.models.fraud_detector import FraudDetector
from src.utils.config import Config
from src.utils.logging import setup_logging
from pathlib import Path

# Setup logging
setup_logging("WARNING", fmt="text")
logger = logging.getLogger(__name__)

def simulate_new_traffic():
    config = Config()
    
    # Load original data source to generate realistic "new" data
    data_path = config.data_dir / "raw" / "creditcard.csv"
    if not data_path.exists():
        logger.error(f"Dataset not found at {data_path}")
        return
    
    df = pd.read_csv(data_path)
    
    # Initialize detector and load the trained model
    detector = FraudDetector(config)
    try:
        detector.load_model()
    except Exception as e:
        logger.error(f"Could not load model: {e}")
        return

    print("\n=== SIMULATING NEW TRANSACTIONS ===")
    print("Sampling data and adding noise to create 'unseen' transactions...\n")

    # Sample 10 transactions (5 fraud, 5 normal if possible) to show capability
    fraud_sample = df[df['Class'] == 1].sample(5, replace=True)
    normal_sample = df[df['Class'] == 0].sample(5, replace=True)
    
    samples = pd.concat([fraud_sample, normal_sample])
    
    # Add noise to features V1-V28 to make them "new"
    feature_cols = [c for c in samples.columns if c.startswith('V')]
    noise = np.random.normal(0, 0.1, size=(len(samples), len(feature_cols)))
    samples[feature_cols] += noise
    
    # Shuffle
    samples = samples.sample(frac=1).reset_index(drop=True)
    
    correct_predictions = 0
    total = len(samples)
    
    print(f"{'ID':<5} | {'True Class':<12} | {'Prob':<10} | {'Pred Class':<10} | {'Result':<10}")
    print("-" * 65)
    
    for idx, row in samples.iterrows():
        # Create a single-row dataframe
        single_tx = pd.DataFrame([row])
        
        # Predict
        result = detector.predict(single_tx)
        
        pred_class = result['predictions'][0]
        prob = result['probabilities'][0]
        true_class = int(row['Class'])
        
        status = "CORRECT" if pred_class == true_class else "MISS"
        if pred_class == true_class:
            correct_predictions += 1
            
        class_label = "FRAUD" if true_class == 1 else "Normal"
        pred_label = "FRAUD" if pred_class == 1 else "Normal"
        
        print(f"{idx:<5} | {class_label:<12} | {prob:.4f}     | {pred_label:<10} | {status}")
        
    print("-" * 65)
    print(f"\nAccuracy on these new simulated transactions: {correct_predictions}/{total} ({(correct_predictions/total)*100:.1f}%)")
    print("===================================\n")

if __name__ == "__main__":
    simulate_new_traffic()
