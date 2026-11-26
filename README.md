# Shravani - Day 10: Comprehensive Model Evaluation & Benchmark Analysis

## 1. Executive Summary

On Day 10, Shravani completed an extensive comparative assessment of seven machine learning architectures developed during Days 7–9. Each model was tested using consistent evaluation protocols under strict zero-data-leakage conditions. The experiments utilized a stratified 80:20 train-test split, with 59 samples reserved exclusively for final testing. The primary objective was to identify the most reliable architecture based on predictive accuracy, class-wise performance, and generalization capability.

## 2. Final Model Performance Leaderboard

| Model | Feature Space | Test Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy | Status |
|---|---|---|---|---|---|---|
| **Random Forest Baseline** | **20-D Hybrid** | **83.05%** | **0.8508** | **0.8246** | **86.43%** | 🏆 **Top Champion** |
| Random Forest Optimized | 20-D Hybrid | 79.66% | 0.8167 | 0.7939 | 0.8274 | Runner Up |
| Logistic Regression Baseline | 20-D Hybrid | 77.97% | 0.7705 | 0.7797 | 0.7881 | Strong Linear Baseline |
| SVM Optimized (C=10) | 20-D Hybrid | 76.27% | 0.7514 | 0.7614 | 0.7607 | Robust Boundary |
| SVM Baseline (C=1) | 20-D Hybrid | 72.88% | 0.7047 | 0.7254 | 0.7179 | Standard RBF |
| Majority Class Baseline | None | 40.68% | 0.1157 | 0.2352 | 0.2000 | Trivial Null Target |
| PyTorch 1D-CNN (Deep Learning) | 180 Raw Bands | 11.86% | 0.1108 | 0.0573 | 0.2286 | Overfitted Small-Sample DL |

## 3. Scientific Findings and Technical Observations

1. **Superior Performance of Ensemble Learning:** The baseline Random Forest architecture achieved the best overall performance using the 20-dimensional hybrid feature representation, combining 8 PCA components with 12 biomarkers. Its 83.05% test accuracy and 0.8508 Macro F1 demonstrate the effectiveness of engineered agronomic features.

2. **Importance of Class Balancing:** Applying balanced class weights improved the model's ability to recognize underrepresented severity categories, particularly Levels 3 and 4. The resulting balanced accuracy of 86.43% indicates stronger performance across different classes.

3. **Limitations of Deep Learning on Small Datasets:** The 1D-CNN architecture performed poorly with only 293 agricultural samples. Its limited generalization highlights the challenges of training high-parameter neural networks on small datasets without external pretraining or larger pixel-level datasets.

4. **Classical Models Demonstrate Better Reliability:** Traditional machine learning approaches, particularly Random Forest and Logistic Regression, provided more consistent predictive performance than the deep learning alternative under the available experimental conditions.

## 4. Final Deliverables

- `Shravani/day10/comprehensive_evaluation.py` – Complete model benchmarking and evaluation implementation.
- `main project/reports/tables/final_model_evaluation_metrics.csv` – Consolidated performance metrics for all evaluated architectures.
- `main project/reports/figures/model_comparison_confusion_matrices.png` – Six-panel visualization comparing model confusion matrices.
- `Shravani/day10/test_day10.py` – Automated testing module for validating final performance benchmarks.

## 5. Conclusion

Day 10 successfully established the final model selection through systematic experimentation and comparative benchmarking. The baseline Random Forest emerged as the leading architecture, demonstrating that carefully engineered hybrid features and balanced class handling can outperform more complex deep learning approaches in limited-data agricultural classification tasks. These findings provide a validated foundation for subsequent model integration and project deployment.