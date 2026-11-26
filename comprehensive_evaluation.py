"""
Shravani - Day 10: Comprehensive Model Evaluation and Comparison Benchmark.
Evaluates all trained candidate architectures (Logistic Regression, Random Forest Baseline,
Random Forest Optimized, SVM Baseline, SVM Optimized, PyTorch 1D-CNN) on identical held-out test sets.
Generates confusion matrices, ROC-AUC, classification reports, and canonical comparison tables.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report
)

# Suppress Intel MKL OpenMP warning
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn

LABEL_NAMES = [
    "L0: Healthy",
    "L1: Asymptomatic",
    "L2: Mild Wilt",
    "L3: Moderate Wilt",
    "L4: Severe Wilt"
]

def run_comprehensive_evaluation():
    print("==================================================")
    print("SHRAVANI DAY 10: COMPREHENSIVE MODEL EVALUATION")
    print("==================================================")
    
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, os.path.join(root_dir, "main project", "src"))
    proc_dir = os.path.join(root_dir, "main project/data/processed")
    models_dir = os.path.join(root_dir, "main project/models/trained")
    reports_fig = os.path.join(root_dir, "main project/reports/figures")
    reports_tab = os.path.join(root_dir, "main project/reports/tables")
    os.makedirs(reports_fig, exist_ok=True)
    os.makedirs(reports_tab, exist_ok=True)

    # 1. Load Data
    X_train_raw = np.load(os.path.join(proc_dir, "X_train_raw.npy"))
    y_train = np.load(os.path.join(proc_dir, "y_train.npy"))
    X_test_raw = np.load(os.path.join(proc_dir, "X_test_raw.npy"))
    y_test = np.load(os.path.join(proc_dir, "y_test.npy"))
    
    # Load 20-D Hybrid Features for ML models
    feat_pipe = joblib.load(os.path.join(root_dir, "main project/models/feature_pipeline.joblib"))
    feats_test = feat_pipe.transform(X_test_raw)
    X_test_hybrid = feats_test["hybrid"]
    X_test_proc = feats_test["full_bands"]

    # 2. Evaluate Models
    eval_results = []
    confusion_matrices = {}

    # (A) Majority Null Predictor
    maj_pred = np.zeros_like(y_test)
    eval_results.append({
        "Model": "Majority Class Baseline",
        "Feature_Space": "None",
        "Accuracy": accuracy_score(y_test, maj_pred),
        "Macro_F1": f1_score(y_test, maj_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, maj_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, maj_pred)
    })
    confusion_matrices["Majority Class Baseline"] = confusion_matrix(y_test, maj_pred, labels=[0, 1, 2, 3, 4])

    # (B) Logistic Regression Baseline
    lr = joblib.load(os.path.join(models_dir, "logistic_regression_baseline.joblib"))
    lr_pred = lr.predict(X_test_hybrid)
    eval_results.append({
        "Model": "Logistic Regression Baseline",
        "Feature_Space": "20-D Hybrid",
        "Accuracy": accuracy_score(y_test, lr_pred),
        "Macro_F1": f1_score(y_test, lr_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, lr_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, lr_pred)
    })
    confusion_matrices["Logistic Regression Baseline"] = confusion_matrix(y_test, lr_pred, labels=[0, 1, 2, 3, 4])

    # (C) SVM Baseline
    svm_base = joblib.load(os.path.join(models_dir, "support_vector_machine_baseline.joblib"))
    svm_b_pred = svm_base.predict(X_test_hybrid)
    eval_results.append({
        "Model": "SVM Baseline (RBF, default C=1)",
        "Feature_Space": "20-D Hybrid",
        "Accuracy": accuracy_score(y_test, svm_b_pred),
        "Macro_F1": f1_score(y_test, svm_b_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, svm_b_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, svm_b_pred)
    })
    confusion_matrices["SVM Baseline"] = confusion_matrix(y_test, svm_b_pred, labels=[0, 1, 2, 3, 4])

    # (D) SVM Optimized
    svm_opt = joblib.load(os.path.join(models_dir, "svm_optimized.joblib"))
    svm_opt_pred = svm_opt.predict(X_test_hybrid)
    eval_results.append({
        "Model": "SVM Optimized (C=10, gamma='scale')",
        "Feature_Space": "20-D Hybrid",
        "Accuracy": accuracy_score(y_test, svm_opt_pred),
        "Macro_F1": f1_score(y_test, svm_opt_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, svm_opt_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, svm_opt_pred)
    })
    confusion_matrices["SVM Optimized"] = confusion_matrix(y_test, svm_opt_pred, labels=[0, 1, 2, 3, 4])

    # (E) Random Forest Baseline
    rf_base = joblib.load(os.path.join(models_dir, "random_forest_baseline.joblib"))
    rf_b_pred = rf_base.predict(X_test_hybrid)
    eval_results.append({
        "Model": "Random Forest Baseline (n=100)",
        "Feature_Space": "20-D Hybrid",
        "Accuracy": accuracy_score(y_test, rf_b_pred),
        "Macro_F1": f1_score(y_test, rf_b_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, rf_b_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, rf_b_pred)
    })
    confusion_matrices["Random Forest Baseline"] = confusion_matrix(y_test, rf_b_pred, labels=[0, 1, 2, 3, 4])

    # (F) Random Forest Optimized
    rf_opt = joblib.load(os.path.join(models_dir, "random_forest_optimized.joblib"))
    rf_opt_pred = rf_opt.predict(X_test_hybrid)
    eval_results.append({
        "Model": "Random Forest Optimized (Tuned, Balanced)",
        "Feature_Space": "20-D Hybrid",
        "Accuracy": accuracy_score(y_test, rf_opt_pred),
        "Macro_F1": f1_score(y_test, rf_opt_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, rf_opt_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, rf_opt_pred)
    })
    confusion_matrices["Random Forest Optimized"] = confusion_matrix(y_test, rf_opt_pred, labels=[0, 1, 2, 3, 4])

    # (G) PyTorch 1D-CNN (from saved weights)
    sys.path.insert(0, os.path.join(root_dir, "main project/src"))
    from models.cnn_model import Spectral1DCNN
    device = torch.device("cpu")
    cnn = Spectral1DCNN(in_bands=180, num_classes=5)
    checkpoint = torch.load(os.path.join(models_dir, "spectral_1d_cnn.pt"), map_location=device)
    if "model_state_dict" in checkpoint:
        cnn.load_state_dict(checkpoint["model_state_dict"])
    else:
        cnn.load_state_dict(checkpoint)
    cnn.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_test_proc, dtype=torch.float32).unsqueeze(1)
        logits = cnn(X_t)
        cnn_pred = torch.argmax(logits, dim=1).numpy()
    eval_results.append({
        "Model": "PyTorch 1D-CNN (Deep Learning)",
        "Feature_Space": "180 Raw Bands",
        "Accuracy": accuracy_score(y_test, cnn_pred),
        "Macro_F1": f1_score(y_test, cnn_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_test, cnn_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, cnn_pred)
    })
    confusion_matrices["PyTorch 1D-CNN"] = confusion_matrix(y_test, cnn_pred, labels=[0, 1, 2, 3, 4])

    # Convert to DataFrame
    df_eval = pd.DataFrame(eval_results)
    table_path = os.path.join(reports_tab, "final_model_evaluation_metrics.csv")
    df_eval.to_csv(table_path, index=False)
    print(f"\nFinal Comparative Evaluation Table saved to:\n  {table_path}")
    print(df_eval.to_string(index=False))

    # 3. Generate Multi-Panel Confusion Matrix Plot
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    cm_models = [
        ("Majority Class Baseline", axes[0]),
        ("Logistic Regression Baseline", axes[1]),
        ("SVM Baseline", axes[2]),
        ("SVM Optimized", axes[3]),
        ("Random Forest Optimized", axes[4]),
        ("PyTorch 1D-CNN", axes[5])
    ]

    for model_name, ax in cm_models:
        cm = confusion_matrices[model_name]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=[f"L{i}" for i in range(5)],
            yticklabels=[f"L{i}" for i in range(5)]
        )
        acc = df_eval[df_eval["Model"].str.contains(model_name.split()[0])]["Accuracy"].values[0]
        f1 = df_eval[df_eval["Model"].str.contains(model_name.split()[0])]["Macro_F1"].values[0]
        ax.set_title(f"{model_name}\nAcc: {acc:.1%} | Macro F1: {f1:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted Level", fontsize=9)
        ax.set_ylabel("True Level", fontsize=9)

    plt.suptitle("TerraSpectra: Comparative Model Confusion Matrices (Held-out Test N=59)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(reports_fig, "model_comparison_confusion_matrices.png")
    fig.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix figure to:\n  {fig_path}")

    # Copy to Shravani Day 10
    import shutil
    shutil.copyfile(fig_path, os.path.join(os.path.dirname(__file__), "model_comparison_confusion_matrices.png"))

if __name__ == "__main__":
    run_comprehensive_evaluation()
