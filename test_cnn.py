import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
import pandas as pd

sys_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "src"))
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
from models.cnn_model import PyTorch1DCNNClassifier

def test_cnn_architecture():
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "models", "trained"))
    pt_path = os.path.join(models_dir, "spectral_1d_cnn.pt")
    assert os.path.exists(pt_path), f"Checkpoint missing at {pt_path}"
    
    # Reload model
    loaded_cnn = PyTorch1DCNNClassifier.load(pt_path)
    assert loaded_cnn.model is not None
    
    # Test forward pass with dummy batch of 3 spectra
    X_dummy = np.random.randn(3, 180).astype(np.float32)
    probs = loaded_cnn.predict_proba(X_dummy)
    preds = loaded_cnn.predict(X_dummy)
    
    assert probs.shape == (3, 5), f"Expected shape (3, 5), got {probs.shape}"
    assert len(preds) == 3
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    print("ALL 1D-CNN ARCHITECTURE & INFERENCE TESTS PASSED!")

if __name__ == "__main__":
    test_cnn_architecture()
