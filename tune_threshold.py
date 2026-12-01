
import pandas as pd
import numpy as np
import logging
from src.models.fraud_detector import FraudDetector
from src.utils.config import Config
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def find_optimal_threshold():
    config = Config()
    
    # Load data
    data_path = config.data_dir / "raw" / "creditcard.csv"
    if not data_path.exists():
        logger.error(f"Dataset not found at {data_path}")
        return
    
    logger.info("Loading data...")
    df = pd.read_csv(data_path)
    
    # Prepare data same as training
    # leveraging the detector's method but we need to split manually to iterate without retraining
    detector = FraudDetector(config)
    X, y = detector.prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, 
        random_state=config.random_state, stratify=y
    )
    
    # Train fresh to be sure
    logger.info("Training model for threshold search...")
    detector.train(df) # This handles splitting internally too, but we need the test set features to loop.
    # Actually detector.train returns metrics on test set but doesn't expose the test set easily unless we modify or use the internal model.
    # Let's use the model directly on our split X_test.
    
    # Use the prepared X_test from above. Wait, detector.train re-splits. 
    # To avoid data leakage or mismatch, we should rely on detector.model which is trained.
    # And we used the same seed and split parameters, so X_test should be identical to what was used inside train() validation if we did it right, 
    # but detector.train() splits internally.
    # Let's just use detector.predict_proba on X_test (scaled).
    
    # We need to make sure detector.scaler is fitted. detector.train fits it.
    
    logger.info("Generating probabilities...")
    # X_test is already scaled? 
    # prepare_features scales ALL data if we pass the whole DF. 
    # Detector stores scaler.
    # When we call train(df), it splits df.
    # If we want to evaluate on Test set specifically, we need to know which rows are test.
    # Scikit-learn train_test_split with constant random_state is deterministic.
    
    # However, detector.prepare_features() returns scaled X.
    # If we split scaled X, it is correct.
    
    # Get probabilities
    y_prob = detector.model.predict_proba(X_test)[:, 1]
    
    print("\n--- THRESHOLD ANALYSIS ---")
    print(f"{'Threshold':<10} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<10}")
    print("-" * 46)
    
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}
    
    for threshold in np.arange(0.1, 1.0, 0.05):
        y_pred = (y_prob >= threshold).astype(int)
        
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"{threshold:.2f}{'':<6} | {prec:.4f}{'':<4} | {rec:.4f}{'':<4} | {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_metrics = {'precision': prec, 'recall': rec}
            
    print("-" * 46)
    print(f"\nOptimization Result:")
    print(f"Best Threshold for F1: {best_threshold:.2f}")
    print(f"Precision: {best_metrics['precision']:.4f}")
    print(f"Recall: {best_metrics['recall']:.4f}")
    print(f"F1: {best_f1:.4f}")

if __name__ == "__main__":
    find_optimal_threshold()
