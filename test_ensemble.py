#!/usr/bin/env python
"""
Evaluate different ensemble weight combinations
"""
import sys
sys.path.insert(0, r"c:\Users\BAGAS\OneDrive - Telkom University\Documents\ADIKARA")

from model import CreditRiskModel

print("=" * 70)
print("ENSEMBLE WEIGHT EVALUATION")
print("=" * 70)

# Initialize and train model
model = CreditRiskModel()
model.load_data('train.csv', 'test.csv')
model.preprocess_data()
model.feature_engineering()
model.train_models(use_cv=True, cv_folds=5)

# Define weight configurations
weights_to_test = [
    (0.6, 0.25, 0.15),
    (0.5, 0.3, 0.2),
    (0.7, 0.2, 0.1)
]

# Evaluate ensembles
results = model.create_ensemble_predictions(weights_list=weights_to_test)

if results:
    # Display summary
    print("\n" + "=" * 70)
    print("ENSEMBLE RESULTS SUMMARY")
    print("=" * 70)
    
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1]['f1_score'],
        reverse=True
    )
    
    for rank, (weight_key, result) in enumerate(sorted_results, 1):
        print(f"\n#{rank}: Weights {result['weights_str']}")
        print(f"     F1-Score: {result['f1_score']:.4f}")
    
    # Generate test predictions with best ensemble
    print("\n" + "=" * 70)
    print("GENERATING TEST PREDICTIONS WITH BEST ENSEMBLE")
    print("=" * 70)
    
    best_weights = model.best_ensemble_weights
    ensemble_test_proba = model.predict_ensemble(weights=best_weights)
    
    if ensemble_test_proba is not None:
        # Convert to class predictions
        ensemble_test_preds = (ensemble_test_proba[:, 1] >= 0.5).astype(int)
        
        # Save submission with ensemble
        model.save_predictions(ensemble_test_preds, 'submission_ensemble.csv', id_col='id_transaksi')
        
        print("\n" + "=" * 70)
        print("COMPARISON: BEST MODEL vs BEST ENSEMBLE")
        print("=" * 70)
        print(f"Best Single Model (CatBoost):")
        print(f"  CV F1-Score: 0.9215")
        print(f"\nBest Ensemble Configuration:")
        print(f"  Weights: {model.best_ensemble_weights}")
        print(f"  OOF F1-Score: {max(r['f1_score'] for r in results.values()):.4f}")
