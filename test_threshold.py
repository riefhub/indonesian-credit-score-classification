#!/usr/bin/env python
"""
Test threshold optimization on ensemble predictions
"""
import sys
sys.path.insert(0, r"c:\Users\BAGAS\OneDrive - Telkom University\Documents\ADIKARA")

import numpy as np
from model import CreditRiskModel

print("=" * 70)
print("THRESHOLD OPTIMIZATION EVALUATION")
print("=" * 70)

# Initialize and train model
model = CreditRiskModel()
model.load_data('train.csv', 'test.csv')
model.preprocess_data()
model.feature_engineering()
model.train_models(use_cv=True, cv_folds=5)

# Create ensemble
weights_to_test = [
    (0.6, 0.25, 0.15),
    (0.5, 0.3, 0.2),
    (0.7, 0.2, 0.1)
]
results = model.create_ensemble_predictions(weights_list=weights_to_test)

# Optimize individual model thresholds
print("\n" + "=" * 70)
print("INDIVIDUAL MODEL THRESHOLD OPTIMIZATION")
print("=" * 70)
individual_results = model.optimize_thresholds_oof(
    model_names=['catboost', 'xgboost', 'random_forest'],
    threshold_range=None,  # Uses 0.1 to 0.9 by default
    cv_folds=5
)

# Optimize ensemble threshold
print("\n" + "=" * 70)
print("ENSEMBLE THRESHOLD OPTIMIZATION")
print("=" * 70)
ensemble_threshold_result = model.optimize_ensemble_threshold_oof(
    weights=model.best_ensemble_weights,
    threshold_range=None
)

# Generate final predictions with optimized threshold
print("\n" + "=" * 70)
print("FINAL PREDICTIONS WITH OPTIMIZED THRESHOLDS")
print("=" * 70)

ensemble_test_proba = model.predict_ensemble(weights=model.best_ensemble_weights)

if ensemble_test_proba is not None:
    # Using optimized threshold
    ensemble_preds_optimized = model.predict_with_threshold(
        ensemble_test_proba,
        threshold=model.ensemble_optimal_threshold,
        model_name='ensemble'
    )
    
    # Using default threshold (0.5)
    ensemble_preds_default = (ensemble_test_proba[:, 1] >= 0.5).astype(int)
    
    # Compare predictions
    diff_count = np.sum(ensemble_preds_optimized != ensemble_preds_default)
    diff_pct = 100 * diff_count / len(ensemble_preds_optimized)
    
    print(f"\nDefault Threshold (0.5):")
    print(f"  Predicted 0: {np.sum(ensemble_preds_default == 0)}")
    print(f"  Predicted 1: {np.sum(ensemble_preds_default == 1)}")
    
    print(f"\nOptimized Threshold ({model.ensemble_optimal_threshold:.2f}):")
    print(f"  Predicted 0: {np.sum(ensemble_preds_optimized == 0)}")
    print(f"  Predicted 1: {np.sum(ensemble_preds_optimized == 1)}")
    
    print(f"\nDifferences: {diff_count} samples ({diff_pct:.2f}%)")
    
    # Save both submissions for comparison
    print("\n" + "=" * 70)
    print("SAVING SUBMISSIONS")
    print("=" * 70)
    
    # Default threshold submission
    model.save_predictions(ensemble_preds_default, 'submission_ensemble_threshold_05.csv', id_col='id_transaksi')
    
    # Optimized threshold submission
    model.save_predictions(ensemble_preds_optimized, 'submission_ensemble_threshold_optimized.csv', id_col='id_transaksi')
    
    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION SUMMARY")
    print("=" * 70)
    print(f"\nDefault Ensemble (threshold=0.5):")
    print(f"  OOF F1-Score: 0.9219")
    print(f"\nOptimized Ensemble (threshold={model.ensemble_optimal_threshold:.2f}):")
    print(f"  OOF F1-Score: {ensemble_threshold_result['best_f1']:.4f}")
    improvement = (ensemble_threshold_result['best_f1'] - 0.9219) * 10000
    if improvement > 0:
        print(f"  Improvement: +{improvement:.0f} bps (basis points)")
    else:
        print(f"  Change: {improvement:.0f} bps")
    
    print(f"\n✅ Submissions saved:")
    print(f"  - submission_ensemble_threshold_05.csv (default threshold)")
    print(f"  - submission_ensemble_threshold_optimized.csv (optimized threshold)")
