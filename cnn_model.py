"""
Shravani Day 9: 1D-CNN Model Snapshot
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main project", "src")))
from models.cnn_model import Spectral1DCNN, PyTorch1DCNNClassifier

__all__ = ["Spectral1DCNN", "PyTorch1DCNNClassifier"]

