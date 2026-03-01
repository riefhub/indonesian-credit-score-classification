#!/usr/bin/env python
"""
Test multi-seed ensemble training and evaluation
"""
import sys
sys.path.insert(0, r"c:\Users\BAGAS\OneDrive - Telkom University\Documents\ADIKARA")

import numpy as np
from model import CreditRiskModel

print("=" * 70)
print("MULTI-SEED ENSEMBLE EVALUATION")
print("=" * 70)

# Initialize and train base model
model = CreditRiskModel()
model.load_data('train.csv', 'test.csv')
model.preprocess_data()
model.feature_engineering()
model.train_models(use_cv=True, cv_folds=5)

# Run multi-seed ensemble training
seeds = [42, 2024, 7, 123, 99]
ensemble_weights = (0.5, 0.3, 0.2)
threshold = 0.4

multi_seed_results = model.train_multi_seed_ensemble(
    seeds=seeds,
    ensemble_weights=ensemble_weights,
    threshold=threshold
)

if multi_seed_results:
    print("\n" + "=" * 70)
    print("MULTI-SEED ENSEMBLE SUMMARY")
    print("=" * 70)
    
    # Generate final predictions with multi-seed ensemble
    avg_test_proba = multi_seed_results['avg_test_proba']
    avg_test_preds = (avg_test_proba[:, 1] >= threshold).astype(int)
    
    print(f"\nFinal Test Predictions (Multi-Seed Ensemble):")
    print(f"  Predicted 0: {np.sum(avg_test_preds == 0)}")
    print(f"  Predicted 1: {np.sum(avg_test_preds == 1)}")
    print(f"  Total: {len(avg_test_preds)}")
    
    # Save submission
    model.save_predictions(avg_test_preds, 'submission_multi_seed_ensemble.csv', id_col='id_transaksi')
    
    print("\n" + "=" * 70)
    print("PERFORMANCE COMPARISON")
    print("=" * 70)
    
    print(f"\n1. Single Seed Baseline (seed=42):")
    print(f"   F1-Score: {multi_seed_results['seed_results'][42]['f1_score']:.4f}")
    
    print(f"\n2. Multi-Seed Ensemble (avg of {len(seeds)} seeds):")
    print(f"   Mean F1:  {multi_seed_results['mean_f1']:.4f}")
    print(f"   Std Dev:  {multi_seed_results['std_f1']:.4f}")
    print(f"   Avg F1:   {multi_seed_results['avg_f1']:.4f}")
    
    # Calculate robustness metrics
    best_seed_f1 = max(r['f1_score'] for r in multi_seed_results['seed_results'].values())
    worst_seed_f1 = min(r['f1_score'] for r in multi_seed_results['seed_results'].values())
    seed_range = best_seed_f1 - worst_seed_f1
    
    print(f"\n3. Robustness Analysis:")
    print(f"   Best Seed F1:    {best_seed_f1:.4f}")
    print(f"   Worst Seed F1:   {worst_seed_f1:.4f}")
    print(f"   F1 Range:        {seed_range:.4f}")
    print(f"   Coefficient of Variation: {(multi_seed_results['std_f1'] / multi_seed_results['mean_f1']):.4f}")
    
    # Ensemble improvement
    improvement_over_baseline = (multi_seed_results['avg_f1'] - 0.9215) * 10000  # vs CatBoost
    improvement_over_weighted = (multi_seed_results['avg_f1'] - 0.9234) * 10000  # vs weighted + threshold
    
    print(f"\n4. Ensemble Value:")
    print(f"   vs CatBoost alone (0.9215):        {improvement_over_baseline:+.0f} bps")
    print(f"   vs Weighted + Threshold (0.9234):  {improvement_over_weighted:+.0f} bps")
    
    print("\n" + "=" * 70)
    print("✅ Multi-seed ensemble submission saved:")
    print("   submission_multi_seed_ensemble.csv")
    print("=" * 70)
