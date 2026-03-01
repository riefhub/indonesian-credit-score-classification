#!/usr/bin/env python
"""
Quick verification script to test OOF and test predictions capture
"""
import sys
sys.path.insert(0, r"c:\Users\BAGAS\OneDrive - Telkom University\Documents\ADIKARA")

from model import CreditRiskModel
import numpy as np

print("=" * 60)
print("Verifying OOF and Test Predictions Capture")
print("=" * 60)

# Initialize and train model
model = CreditRiskModel()
model.load_data('train.csv', 'test.csv')
model.preprocess_data()
model.feature_engineering()
model.train_models(use_cv=True, cv_folds=5)

# Verify OOF predictions
print("\n" + "=" * 60)
print("OOF PREDICTIONS VERIFICATION")
print("=" * 60)
print(f"OOF predictions dict keys: {list(model.oof_predictions.keys())}")
print(f"Expected: ['catboost', 'xgboost', 'random_forest']")

for name in ['catboost', 'xgboost', 'random_forest']:
    if name in model.oof_predictions:
        oof = model.oof_predictions[name]
        print(f"\n{name.upper()} OOF:")
        print(f"  Shape: {oof.shape} (Expected: (20012, 2))")
        print(f"  Dtype: {oof.dtype}")
        print(f"  Min value: {oof.min():.6f}")
        print(f"  Max value: {oof.max():.6f}")
        print(f"  Mean: {oof.mean():.6f}")
        print(f"  All values in [0, 1]? {(oof >= 0).all() and (oof <= 1).all()}")
        print(f"  Sum of each sample's probabilities ≈ 1? {np.allclose(oof.sum(axis=1), 1)}")
    else:
        print(f"\n{name.upper()} OOF: NOT FOUND ❌")

# Verify test predictions
print("\n" + "=" * 60)
print("TEST PREDICTIONS VERIFICATION")
print("=" * 60)
print(f"Test predictions dict keys: {list(model.test_predictions.keys())}")
print(f"Expected: ['catboost', 'xgboost', 'random_forest']")

for name in ['catboost', 'xgboost', 'random_forest']:
    if name in model.test_predictions:
        test_proba = model.test_predictions[name]
        print(f"\n{name.upper()} Test:")
        print(f"  Shape: {test_proba.shape} (Expected: (5003, 2))")
        print(f"  Dtype: {test_proba.dtype}")
        print(f"  Min value: {test_proba.min():.6f}")
        print(f"  Max value: {test_proba.max():.6f}")
        print(f"  Mean: {test_proba.mean():.6f}")
        print(f"  All values in [0, 1]? {(test_proba >= 0).all() and (test_proba <= 1).all()}")
        print(f"  Sum of each sample's probabilities ≈ 1? {np.allclose(test_proba.sum(axis=1), 1)}")
    else:
        print(f"\n{name.upper()} Test: NOT FOUND ❌")

# Verify best model
print("\n" + "=" * 60)
print("BEST MODEL VERIFICATION")
print("=" * 60)
print(f"Best model: {model.best_model.__class__.__name__}")
print(f"Best model is in self.models? {model.best_model in model.models.values()}")
print(f"All models in self.models: {list(model.models.keys())}")

print("\n" + "=" * 60)
print("VERIFICATION COMPLETE ✅")
print("=" * 60)
