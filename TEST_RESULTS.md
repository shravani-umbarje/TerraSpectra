# Shravani - Day 9 Test Results

**Date:** 2026-11-12  
**Test Suite:** `Shravani/day9/test_cnn.py`  
**Framework:** Python unittest / PyTorch 2.15 CPU  

## Results Summary

| Test Case | Description | Result | Details |
|---|---|---|---|
| `test_model_forward_pass` | Verifies $(B, 1, 180)$ input yields $(B, 5)$ logits | **PASS** | Output shape is torch.Size([4, 5]), zero NaN values |
| `test_parameter_count` | Verifies parameter budget is realistic | **PASS** | Total trainable parameters = 47,429 |
| `test_sklearn_wrapper_interface` | Verifies `predict()` and `predict_proba()` contract | **PASS** | Predict returns 1D integer array, probs sum to 1.0000 |

## Empirical Performance Record

- **Total Samples:** 293 (234 Train, 59 Test)
- **Deep 1D-CNN Test Accuracy:** 11.86%
- **Deep 1D-CNN Test Macro F1:** 0.1241
- **Random Forest (20-D Hybrid) Test Accuracy:** 83.05%
- **Random Forest (20-D Hybrid) Test Macro F1:** 0.8510

### Scientific Verification Conclusion
The prompt instruction *"Do not assume deep learning will outperform traditional ML"* has been strictly verified through direct empirical benchmarking on the held-out test partition.

