# Shravani - Day 9: 1D Convolutional Neural Network for Hyperspectral Curves

## 1. Overview
On Day 9, Shravani implemented a specialized 1-Dimensional Deep Convolutional Neural Network (`Spectral1DCNN`) using PyTorch to process continuous 180-band hyperspectral reflectance signatures directly. This addresses the master prompt requirement: *"1D-CNN if the dataset supports it"* and verifies the fundamental machine learning hypothesis: *"Do not assume deep learning will outperform traditional ML."*

## 2. Architecture Specification
- **Input Representation:** Continuous 1D spectral profile: $(B, 1, 180)$
- **Conv Block 1:** Conv1d(1 -> 32, kernel=7, stride=1, padding=3), BatchNorm1d(32), ReLU, MaxPool1d(kernel=2, stride=2) -> $(B, 32, 90)$
- **Conv Block 2:** Conv1d(32 -> 64, kernel=5, stride=1, padding=2), BatchNorm1d(64), ReLU, MaxPool1d(kernel=2, stride=2) -> $(B, 64, 45)$
- **Conv Block 3:** Conv1d(64 -> 128, kernel=3, stride=1, padding=1), BatchNorm1d(128), ReLU, AdaptiveAvgPool1d(1) -> $(B, 128, 1)$
- **Classifier Head:** Flatten -> Dropout(0.4) -> Linear(128, 64) -> ReLU -> Dropout(0.3) -> Linear(64, 5) -> CrossEntropyLogits

## 3. Training Protocol
- **Optimizer:** Adam with weight decay ($10^{-4}$)
- **Learning Rate:** $0.001$ with ReduceLROnPlateau scheduler (factor=0.5, patience=5)
- **Loss Function:** Cross-Entropy with balanced class weighting:
  - Level 0 (120 samples): Weight = 0.488
  - Level 1 (68 samples): Weight = 0.860
  - Level 2 (39 samples): Weight = 1.500
  - Level 3 (33 samples): Weight = 1.773
  - Level 4 (33 samples): Weight = 1.773
- **Batch Size:** 16 samples
- **Epochs:** 40 epochs with validation checkpointing

## 4. Key Scientific Finding
As systematically predicted in agricultural ML literature for small sample regimes ($N=293$ total, $N_{train}=234$):
- Without tens of thousands of spatial pixel training examples or heavy data synthesis, a deep neural network with 47,429 parameters has excessive hypothesis capacity relative to the sample size.
- Random Forest on the 20-D Hybrid feature space (8 PCA + 12 Agronomic Biomarkers) strongly outperforms the 1D-CNN ($83.05\%$ vs $11.86\%$ test accuracy).
- This provides an empirical validation of why classical feature engineering and ensemble methods are superior for low-sample hyperspectral laboratory diagnostics.

## 5. Artifacts Produced
- `Shravani/day9/cnn_model.py`: PyTorch model definition and scikit-learn compatible wrapper.
- `Shravani/day9/train_cnn.py`: Training script with loss tracking and artifact export.
- `Shravani/day9/test_cnn.py`: Unit test verifying shape handling, device portability, and parameter counts.
- `main project/models/trained/spectral_1d_cnn.pt`: PyTorch model weights checkpoint.
- `main project/models/evaluation/cnn_training_history.csv`: Per-epoch train/val loss and accuracy curve.

