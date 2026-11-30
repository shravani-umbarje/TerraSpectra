# Shravani – Day 10: Comprehensive Machine Learning Evaluation & Performance Benchmarking

## 1. Executive Summary

Day 10 focused on completing a comprehensive performance evaluation of seven machine learning architectures developed throughout Days 7–9. Shravani conducted systematic experiments to compare the predictive capabilities, classification efficiency, and generalization performance of each model. All architectures were evaluated using identical experimental conditions with strict prevention of data leakage. A stratified 80:20 train-test splitting strategy was implemented, reserving 59 samples exclusively for final model assessment. The objective was to identify the most effective classification approach for agricultural disease severity prediction through reliable quantitative evaluation.

## 2. Comparative Model Performance Analysis

| Model | Feature Space | Test Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy | Status |
|---|---|---|---|---|---|---|
| **Random Forest Baseline** | **20-D Hybrid** | **83.05%** | **0.8508** | **0.8246** | **86.43%** | 🏆 **Top Champion** |
| Random Forest Optimized | 20-D Hybrid | 79.66% | 0.8167 | 0.7939 | 0.8274 | Runner Up |
| Logistic Regression Baseline | 20-D Hybrid | 77.97% | 0.7705 | 0.7797 | 0.7881 | Strong Linear Baseline |
| SVM Optimized (C=10) | 20-D Hybrid | 76.27% | 0.7514 | 0.7614 | 0.7607 | Robust Boundary |
| SVM Baseline (C=1) | 20-D Hybrid | 72.88% | 0.7047 | 0.7254 | 0.7179 | Standard RBF |
| Majority Class Baseline | None | 40.68% | 0.1157 | 0.2352 | 0.2000 | Trivial Null Target |
| PyTorch 1D-CNN (Deep Learning) | 180 Raw Bands | 11.86% | 0.1108 | 0.0573 | 0.2286 | Overfitted Small-Sample DL |

## 3. Experimental Findings and Scientific Insights

1. **Effectiveness of Hybrid Feature Engineering:** The baseline Random Forest classifier delivered the highest predictive performance among all seven evaluated architectures. Its input representation consisted of 20 hybrid features, integrating 8 PCA-derived components with 12 selected biomarkers. Achieving 83.05% test accuracy and 0.8508 Macro F1 demonstrates the potential of combining dimensionality reduction with meaningful agronomic indicators.

2. **Impact of Balanced Class Weights:** Class-weight balancing played an important role in addressing the unequal distribution of agricultural disease severity categories. It helped improve recognition of less-represented classes, particularly Levels 3 and 4. The champion model achieved 86.43% balanced accuracy, indicating strong average classification performance across individual classes.

3. **Deep Learning Performance Limitations:** The experimental 1D-CNN architecture, trained using 180 raw spectral bands, achieved only 11.86% test accuracy on the available dataset of 293 agricultural samples. This result highlights the difficulty of training parameter-intensive neural networks with limited observations. Without external pretraining, additional training samples, or suitable pixel-level datasets, deep learning architectures may struggle to achieve reliable generalization.

4. **Comparative Advantage of Traditional Machine Learning:** Classical classification algorithms demonstrated better predictive performance than the evaluated deep learning architecture. Random Forest, Logistic Regression, and SVM produced substantially stronger results under the same experimental conditions. These observations emphasize that model selection should be driven by empirical performance rather than architectural complexity.

5. **Reliability of the Evaluation Framework:** Maintaining a separate held-out test partition and applying consistent evaluation procedures ensured a fair comparison between candidate architectures. Multiple metrics, including Macro F1, Weighted F1, and Balanced Accuracy, provided a broader understanding of classification performance beyond overall accuracy.

## 4. Development Deliverables

- `Shravani/day10/comprehensive_evaluation.py` – Implementation of the comprehensive evaluation engine for comparing machine learning architectures and generating benchmark results.
- `main project/reports/tables/final_model_evaluation_metrics.csv` – Consolidated CSV report containing the final evaluation metrics of all seven candidate models.
- `main project/reports/figures/model_comparison_confusion_matrices.png` – Six-panel graphical comparison of model confusion matrices for visual analysis of classification performance.
- `Shravani/day10/test_day10.py` – Automated validation script designed to verify evaluation functionality and confirm the defined model performance benchmarks.

## 5. Final Conclusion

Day 10