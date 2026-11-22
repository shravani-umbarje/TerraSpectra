# Shravani - Day 9 Changelog

## [Day 9] - 2026-11-12

### Added
- Created `Spectral1DCNN` in `Shravani/day9/cnn_model.py` and `main project/src/models/cnn_model.py`.
- Implemented multi-scale 1D convolutional feature extraction tailored for spectral continuum.
- Implemented `PyTorch1DCNNClassifier` scikit-learn wrapper exposing standard `.fit()`, `.predict()`, and `.predict_proba()` API.
- Added class-weighted cross-entropy loss to handle dataset skew.
- Created `Shravani/day9/train_cnn.py` supporting training history recording, checkpoint saving, and test evaluation.
- Added unit tests in `Shravani/day9/test_cnn.py` verifying batch dimensions, output shape, and scikit-learn wrapper integration.
- Documented empirical comparison between deep learning and classical ML in small-sample hyperspectral remote sensing.

### Changed
- Integrated OpenMP conflict mitigation (`KMP_DUPLICATE_LIB_OK=TRUE`) for Windows environments.

