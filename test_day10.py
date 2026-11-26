"""
Shravani - Day 10 Test Suite
Validates comprehensive model evaluation benchmark table and figures.
"""

import os
import pandas as pd

def test_shravani_day10():
    print("Testing Shravani Day 10 Evaluation Deliverables...")
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    fig1 = os.path.join(root_dir, "main project/reports/figures/model_comparison_confusion_matrices.png")
    fig2 = os.path.join(os.path.dirname(__file__), "model_comparison_confusion_matrices.png")
    tab1 = os.path.join(root_dir, "main project/reports/tables/final_model_evaluation_metrics.csv")
    
    assert os.path.exists(fig1), f"Missing {fig1}"
    assert os.path.exists(fig2), f"Missing {fig2}"
    assert os.path.exists(tab1), f"Missing {tab1}"
    
    df = pd.read_csv(tab1)
    assert len(df) == 7, f"Expected 7 evaluated models, got {len(df)}"
    assert "Macro_F1" in df.columns
    assert "Balanced_Accuracy" in df.columns
    
    # Check that Random Forest achieves top performance
    best_row = df.loc[df["Macro_F1"].idxmax()]
    assert "Random Forest" in best_row["Model"]
    assert best_row["Accuracy"] > 0.80
    
    print("✔ All Shravani Day 10 tests passed!")

if __name__ == "__main__":
    test_shravani_day10()

