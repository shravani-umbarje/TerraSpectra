"""
Shravani Day 9: 1D-CNN Model Training & Evaluation Pipeline
Author: Shravani (Machine Learning Specialist)
Description: Trains 1D-CNN on full 180-band spectral sequences, monitors loss convergence,
evaluates on held-out test split, and exports weights and metrics.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "src")))
from data.loader import HyperspectralDataLoader
from models.split_manager import DatasetSplitManager
from preprocessing.pipeline import SpectralPreprocessingPipeline
from models.cnn_model import PyTorch1DCNNClassifier

def train_and_evaluate_cnn():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "data", "raw", "tomato_wilt", "Tomato bacterial wilt dataset"))
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "models", "trained"))
    eval_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "models", "evaluation"))
    tables_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "reports", "tables"))
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    
    loader = HyperspectralDataLoader(data_dir)
    X_raw, y, df = loader.load_average_spectra()
    
    # 80/20 Stratified Split
    split_mgr = DatasetSplitManager(random_state=42)
    X_tr_raw, X_te_raw, y_train, y_test, tr_idx, te_idx = split_mgr.stratified_train_test_split(X_raw, y, test_size=0.20)
    
    # Fit preprocessing pipeline (SNV + SG) on Train
    pipe = SpectralPreprocessingPipeline(mode="snv_smooth")
    pipe.fit(X_tr_raw)
    X_train = pipe.transform(X_tr_raw)
    X_test = pipe.transform(X_te_raw)
    
    print("=== 1D-CONVOLUTIONAL NEURAL NETWORK TRAINING (SHRAVANI - DAY 9) ===")
    print(f"Training instances: {X_train.shape[0]} | Test instances: {X_test.shape[0]}")
    print(f"Spectral Input Dimension: 180 continuous bands")
    
    cnn = PyTorch1DCNNClassifier(in_bands=180, num_classes=5, epochs=60, lr=0.001, batch_size=32, random_state=42)
    cnn.fit(X_train, y_train)
    
    # Evaluate
    y_pred = cnn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    f1_wt = f1_score(y_test, y_pred, average="weighted")
    bacc = balanced_accuracy_score(y_test, y_pred)
    
    print("\n--- 1D-CNN Test Evaluation ---")
    print(f"Test Accuracy:         {acc*100:.2f}%")
    print(f"Macro F1 Score:        {f1_mac:.4f}")
    print(f"Weighted F1 Score:     {f1_wt:.4f}")
    print(f"Balanced Accuracy:     {bacc*100:.2f}%")
    
    # Save model checkpoint
    model_save_path = os.path.join(models_dir, "spectral_1d_cnn.pt")
    cnn.save(model_save_path)
    print(f"\nSaved 1D-CNN checkpoint to: {model_save_path}")
    
    # Save training history
    history_df = pd.DataFrame(cnn.history_)
    history_path = os.path.join(eval_dir, "cnn_training_history.csv")
    history_df.to_csv(history_path, index=False)
    print(f"Saved training history to: {history_path}")
    
    # Save comparison record
    rec = {
        "model_name": "1D-CNN (PyTorch)",
        "test_accuracy": round(acc, 4),
        "macro_f1": round(f1_mac, 4),
        "weighted_f1": round(f1_wt, 4),
        "balanced_accuracy": round(bacc, 4)
    }
    pd.DataFrame([rec]).to_csv(os.path.join(tables_dir, "cnn_evaluation_metrics.csv"), index=False)
    
    return cnn, rec

if __name__ == "__main__":
    train_and_evaluate_cnn()

