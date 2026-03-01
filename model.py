import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

from feature_engineering import CreditRiskFeatureEngineer

class CreditRiskModel:

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_columns = None
        self.best_model = None
        self.oof_predictions = {}  # Store out-of-fold predictions
        self.test_predictions = {}  # Store test-set probability predictions
        self.optimal_thresholds = {}  # Store optimal threshold for each model
        self.mean_thresholds = {}  # Store mean threshold across folds for each model
        self.seed_models = {}  # Store models trained with different seeds
        self.seed_test_predictions = {}  # Store test predictions for each seed
        self.seed_oof_predictions = {}  # Store OOF predictions for each seed
        self.fe = CreditRiskFeatureEngineer(verbose=True)  # Feature engineer instance
        
    def load_data(self, train_path, test_path=None):

        self.train_df = pd.read_csv(train_path)
        print(f"Training data shape: {self.train_df.shape}")
        
        if test_path:
            self.test_df = pd.read_csv(test_path)
            print(f"Test data shape: {self.test_df.shape}")
        else:
            self.test_df = None
            
        return self
    
    def explore_data(self):

        print("\n=== Data Exploration ===")
        print(f"\nTraining Data Shape: {self.train_df.shape}")
        print(f"Columns: {list(self.train_df.columns)}")
        
        print(f"\nMissing Values:")
        missing = self.train_df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found!")
        
        print(f"\nTarget Distribution (status_gagal_bayar):")
        if 'status_gagal_bayar' in self.train_df.columns:
            target_dist = self.train_df['status_gagal_bayar'].value_counts()
            print(target_dist)
            default_count = target_dist.get(1, 0)
            print(f"Default Rate: {(default_count / len(self.train_df) * 100):.2f}%")
        elif 'target' in self.train_df.columns:
            target_dist = self.train_df['target'].value_counts()
            print(target_dist)
        
        categorical_cols = self.train_df.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            print(f"\nCategorical Variables:")
            for col in categorical_cols[:5]:  # Show first 5
                print(f"  {col}: {self.train_df[col].nunique()} unique values")
                print(f"    Top values: {self.train_df[col].value_counts().head(3).to_dict()}")
        
        numerical_cols = self.train_df.select_dtypes(include=[np.number]).columns.tolist()
        if numerical_cols:
            print(f"\nNumerical Variables Summary:")
            print(self.train_df[numerical_cols].describe())
        
        print(f"\nFirst 3 rows:")
        print(self.train_df.head(3))
        
    def preprocess_data(self, target_col='status_gagal_bayar', id_col='id_transaksi'):

        print("\n=== Preprocessing Data ===")
        
        if target_col in self.train_df.columns:
            self.y_train = self.train_df[target_col]
            cols_to_drop = [target_col]
            if id_col in self.train_df.columns:
                cols_to_drop.append(id_col)
                self.train_id_col = id_col
            self.X_train = self.train_df.drop(columns=cols_to_drop)
        else:
            self.X_train = self.train_df.copy()
            self.y_train = None
            if id_col in self.train_df.columns:
                self.train_id_col = id_col
            else:
                self.train_id_col = None
            
        if self.test_df is not None:
            if id_col in self.test_df.columns:
                self.test_id_col = id_col
                self.test_ids = self.test_df[id_col].copy()
                self.X_test = self.test_df.drop(columns=[id_col])
            else:
                self.test_id_col = None
                self.test_ids = None
                self.X_test = self.test_df.copy()
        else:
            self.X_test = None
            self.test_id_col = None
            self.test_ids = None
        
        date_cols = []
        for col in self.X_train.columns:
            if 'tanggal' in col.lower() or 'date' in col.lower():
                date_cols.append(col)
        
        categorical_cols = [col for col in self.X_train.select_dtypes(include=['object', 'category']).columns 
                           if col not in date_cols]
        numerical_cols = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        if date_cols:
            print(f"Date columns (will be processed in feature engineering): {date_cols}")
        print(f"Categorical columns: {categorical_cols}")
        print(f"Numerical columns: {numerical_cols}")
        
        for col in numerical_cols:
            if self.X_train[col].isnull().sum() > 0:
                median_val = self.X_train[col].median()
                self.X_train[col].fillna(median_val, inplace=True)
                if self.X_test is not None:
                    self.X_test[col].fillna(median_val, inplace=True)
        
        for col in categorical_cols:
            if self.X_train[col].isnull().sum() > 0:
                mode_val = self.X_train[col].mode()[0] if len(self.X_train[col].mode()) > 0 else 'Unknown'
                self.X_train[col].fillna(mode_val, inplace=True)
                if self.X_test is not None:
                    self.X_test[col].fillna(mode_val, inplace=True)
        
        for col in categorical_cols:
            le = LabelEncoder()
            test_col_series = self.X_test[col] if (self.X_test is not None and col in self.X_test.columns) else pd.Series(dtype=str)
            combined = pd.concat([self.X_train[col].astype(str), test_col_series.astype(str)])
            le.fit(combined)

            self.X_train[col] = le.transform(self.X_train[col].astype(str))
            if self.X_test is not None and col in self.X_test.columns:
                self.X_test[col] = le.transform(self.X_test[col].astype(str))

            self.label_encoders[col] = le
        
        self.feature_columns = self.X_train.columns.tolist()
        
        print(f"\nPreprocessed training data shape: {self.X_train.shape}")
        if self.X_test is not None:
            print(f"Preprocessed test data shape: {self.X_test.shape}")
        
        return self
    
    def feature_engineering(self):

        print("\n=== Feature Engineering ===")
        
        # Engineer training data
        self.X_train = self.fe.engineer_features(self.train_df, is_train=True)
        
        if self.X_test is not None:
            # Engineer test data (uses learned encoders)
            self.X_test = self.fe.engineer_features(self.test_df, is_train=False)
        
        # Drop original categorical columns that have been encoded
        categorical_cols_to_drop = [
            'provinsi', 'jenis_pinjaman', 'sektor_usaha', 'pendidikan', 'jenis_jaminan',
            'status_peminjam', 'tanggal_pencairan', 'status_gagal_bayar', 'id_transaksi'
        ]
        
        cols_to_drop = [col for col in categorical_cols_to_drop if col in self.X_train.columns]
        if cols_to_drop:
            self.X_train = self.X_train.drop(columns=cols_to_drop)
            if self.X_test is not None:
                self.X_test = self.X_test.drop(columns=[col for col in cols_to_drop if col in self.X_test.columns])
        
        # Convert categorical columns to numeric (like durasi_bins)
        for col in self.X_train.columns:
            if self.X_train[col].dtype == 'object' or self.X_train[col].dtype.name == 'category':
                # Use label encoding for categorical columns
                le = LabelEncoder()
                test_col_series = self.X_test[col] if (self.X_test is not None and col in self.X_test.columns) else pd.Series(dtype=str)
                combined = pd.concat([self.X_train[col].astype(str), test_col_series.astype(str)])
                le.fit(combined)
                self.X_train[col] = le.transform(self.X_train[col].astype(str))
                if self.X_test is not None and col in self.X_test.columns:
                    self.X_test[col] = le.transform(self.X_test[col].astype(str))
        
        print("Feature engineering completed.")
        print(f"Training features: {self.X_train.shape[1]} columns")
        if self.X_test is not None:
            print(f"Test features: {self.X_test.shape[1]} columns")
            if set(self.X_train.columns) == set(self.X_test.columns):
                print("Train and test have matching columns")
            else:
                print("WARNING: Train and test columns don't match!")
        
        return self
    
    def train_models(self, use_cv=True, cv_folds=5):
        print("\n=== Training Models ===")
        
        if self.y_train is None:
            print("No target variable found. Skipping training.")
            return self
        
        # Handle inf and NaN values
        print("Cleaning data (handling inf/NaN values)...")
        self.X_train = self.X_train.replace([np.inf, -np.inf], np.nan)
        self.X_train = self.X_train.fillna(self.X_train.mean())
        if self.X_test is not None:
            self.X_test = self.X_test.replace([np.inf, -np.inf], np.nan)
            self.X_test = self.X_test.fillna(self.X_test.mean())
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        self.scalers['main'] = scaler
        
        models_to_train = {
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            ),
            'catboost': CatBoostClassifier(
                iterations=100,
                depth=5,
                learning_rate=0.1,
                random_state=42,
                verbose=False,
                thread_count=-1
            ),
            'xgboost': XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            )
        }
        
        best_score = 0
        best_model_name = None
        
        # Models for which we'll capture OOF and test predictions
        ensemble_models = {'catboost', 'xgboost', 'random_forest'}
        
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            
            if use_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
                scores = cross_val_score(model, X_train_scaled, self.y_train, 
                                        cv=cv, scoring='f1_macro')
                mean_score = scores.mean()
                std_score = scores.std()
                print(f"CV Macro F1-Score: {mean_score:.4f} (+/- {std_score:.4f})")
                
                # Capture OOF predictions for ensemble models
                if name in ensemble_models:
                    oof_preds = np.zeros((X_train_scaled.shape[0], 2))  # 2 classes
                    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
                    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train_scaled, self.y_train)):
                        X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
                        y_tr = self.y_train.iloc[train_idx]
                        
                        # Fit model on this fold's training data
                        fold_model = model.__class__(**model.get_params())
                        fold_model.fit(X_tr, y_tr)
                        
                        # Get probability predictions on validation fold
                        oof_preds[val_idx] = fold_model.predict_proba(X_val)
                    
                    self.oof_predictions[name] = oof_preds
                    print(f"  OOF predictions shape: {oof_preds.shape}")
                
                if mean_score > best_score:
                    best_score = mean_score
                    best_model_name = name
            else:
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_train_scaled, self.y_train, test_size=0.2, 
                    random_state=42, stratify=self.y_train
                )
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_val)
                score = f1_score(y_val, y_pred, average='macro')
                print(f"Validation Macro F1-Score: {score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_model_name = name
            
            model.fit(X_train_scaled, self.y_train)
            self.models[name] = model
        
        if not self.models:
            raise RuntimeError("No models were trained.")

        if best_model_name is None:
            # fallback: choose the first trained model if none improved best_score
            best_model_name = next(iter(self.models))
            print(f"No model achieved a positive CV/validation score; defaulting to '{best_model_name}'.")

        self.best_model = self.models[best_model_name]
        print(f"\nBest model: {best_model_name} with Macro F1-Score: {best_score:.4f}")
        
        # Generate test-set probability predictions for ensemble models
        if self.X_test is not None:
            X_test_scaled = self.scalers['main'].transform(self.X_test)
            print(f"\n=== Generating Test Predictions ===")
            for name in ensemble_models:
                if name in self.models:
                    test_proba = self.models[name].predict_proba(X_test_scaled)
                    self.test_predictions[name] = test_proba
                    print(f"  {name} test predictions shape: {test_proba.shape}")
        
        return self
    
    def evaluate_macro_f1(self, y_true, y_pred):
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        print(f"\nMacro F1-Score: {macro_f1:.4f}")
        
        if len(np.unique(y_true)) == 2:
            f1_class_0 = f1_score(y_true, y_pred, average=None, labels=[0])[0]
            f1_class_1 = f1_score(y_true, y_pred, average=None, labels=[1])[0]
            print(f"F1-Score Class 0: {f1_class_0:.4f}")
            print(f"F1-Score Class 1: {f1_class_1:.4f}")
            print(f"Macro F1 = (F1_class_0 + F1_class_1) / 2 = ({f1_class_0:.4f} + {f1_class_1:.4f}) / 2 = {macro_f1:.4f}")
        
        return macro_f1
    
    def predict(self, return_proba=False):
        if self.best_model is None:
            print("No model trained yet. Please train models first.")
            return None
        
        if self.X_test is None:
            print("No test data available.")
            return None
        
        print("\n=== Making Predictions ===")
        
        X_test_scaled = self.scalers['main'].transform(self.X_test)
        
        if return_proba:
            predictions = self.best_model.predict_proba(X_test_scaled)[:, 1]
            print("Returning probability predictions.")
        else:
            predictions = self.best_model.predict(X_test_scaled)
            print("Returning class predictions (0 or 1) for Macro F1-Score evaluation.")
        
        print(f"Predictions shape: {predictions.shape}")
        return predictions
    
    def save_predictions(self, predictions, output_path='submission.csv', id_col='id_transaksi'):
        if self.X_test is None:
            print("No test data available.")
            return
        
        if self.test_ids is not None:
            ids = self.test_ids
        elif id_col in self.X_test.columns:
            ids = self.X_test[id_col]
        else:
            ids = range(len(predictions))
            print(f"Warning: {id_col} not found. Using sequential IDs.")
        
        preds = np.array(predictions)
        if np.issubdtype(preds.dtype, np.floating) and preds.min() >= 0.0 and preds.max() <= 1.0:
            preds = (preds >= 0.5).astype(int)
        else:
            preds = preds.astype(int)
        
        submission_df = pd.DataFrame({
            'id_transaksi': ids,
            'status_gagal_bayar': preds
        })
        
        submission_df.to_csv(output_path, index=False)
        print(f"\nPredictions saved to {output_path}")
        print(f"Submission format: id_transaksi, status_gagal_bayar")
        print(f"Shape: {submission_df.shape}")
        print(f"\nFirst few rows:")
        print(submission_df.head())
        return submission_df
    
    def create_ensemble_predictions(self, weights_list=None, cv_folds=5):
        """
        Create ensemble predictions by combining OOF predictions from 3 models
        with different weights and evaluate using CV F1-score.
        
        Args:
            weights_list: List of weight tuples (catboost, xgboost, random_forest)
            cv_folds: Number of CV folds for evaluation
        
        Returns:
            Dictionary with ensemble results
        """
        if not self.oof_predictions:
            print("No OOF predictions found. Run train_models(use_cv=True) first.")
            return None
        
        # Default weights if not provided
        if weights_list is None:
            weights_list = [
                (0.6, 0.25, 0.15),
                (0.5, 0.3, 0.2),
                (0.7, 0.2, 0.1)
            ]
        
        ensemble_models_names = ['catboost', 'xgboost', 'random_forest']
        
        # Verify all models have OOF predictions
        missing = [m for m in ensemble_models_names if m not in self.oof_predictions]
        if missing:
            print(f"Warning: OOF predictions missing for: {missing}")
            return None
        
        print("\n" + "=" * 70)
        print("ENSEMBLE EVALUATION WITH DIFFERENT WEIGHTS")
        print("=" * 70)
        
        results = {}
        best_ensemble = None
        best_score = 0
        
        for weight_tuple in weights_list:
            weight_cb, weight_xgb, weight_rf = weight_tuple
            
            # Validate weights sum to 1
            weight_sum = weight_cb + weight_xgb + weight_rf
            if abs(weight_sum - 1.0) > 1e-6:
                print(f"\nWarning: Weights {weight_tuple} sum to {weight_sum}, not 1.0")
            
            # Create weighted ensemble OOF predictions
            oof_catboost = self.oof_predictions['catboost']
            oof_xgboost = self.oof_predictions['xgboost']
            oof_random_forest = self.oof_predictions['random_forest']
            
            # Weighted average of probabilities
            ensemble_oof = (
                weight_cb * oof_catboost +
                weight_xgb * oof_xgboost +
                weight_rf * oof_random_forest
            )
            
            # Convert probabilities to class predictions
            ensemble_preds = (ensemble_oof[:, 1] >= 0.5).astype(int)
            
            # Evaluate F1-score on OOF predictions
            f1_score_ensemble = f1_score(self.y_train, ensemble_preds, average='macro')
            
            weight_str = f"CB:{weight_cb:.2f} | XGB:{weight_xgb:.2f} | RF:{weight_rf:.2f}"
            print(f"\nWeights: {weight_str}")
            print(f"  Macro F1-Score (OOF): {f1_score_ensemble:.4f}")
            
            results[str(weight_tuple)] = {
                'weights': weight_tuple,
                'weights_str': weight_str,
                'f1_score': f1_score_ensemble,
                'ensemble_proba': ensemble_oof,
                'ensemble_preds': ensemble_preds
            }
            
            if f1_score_ensemble > best_score:
                best_score = f1_score_ensemble
                best_ensemble = str(weight_tuple)
        
        print("\n" + "-" * 70)
        print(f"Best Ensemble Configuration: {results[best_ensemble]['weights_str']}")
        print(f"Best Macro F1-Score: {best_score:.4f}")
        print("=" * 70)
        
        # Store best ensemble info
        self.best_ensemble_weights = results[best_ensemble]['weights']
        self.best_ensemble_oof = results[best_ensemble]['ensemble_proba']
        self.best_ensemble_preds = results[best_ensemble]['ensemble_preds']
        
        return results
    
    def predict_ensemble(self, weights=None):
        """
        Generate ensemble predictions on test set using specified or best weights.
        
        Args:
            weights: Tuple of (catboost, xgboost, random_forest) weights
                    If None, uses best_ensemble_weights
        
        Returns:
            Ensemble probability predictions for test set
        """
        if not self.test_predictions:
            print("No test predictions found. Run train_models(use_cv=True) first.")
            return None
        
        if weights is None:
            if not hasattr(self, 'best_ensemble_weights'):
                print("No ensemble weights specified and no best ensemble found.")
                print("Run create_ensemble_predictions() first.")
                return None
            weights = self.best_ensemble_weights
        
        weight_cb, weight_xgb, weight_rf = weights
        
        # Create weighted ensemble test predictions
        test_cb = self.test_predictions['catboost']
        test_xgb = self.test_predictions['xgboost']
        test_rf = self.test_predictions['random_forest']
        
        # Weighted average of probabilities
        ensemble_test = (
            weight_cb * test_cb +
            weight_xgb * test_xgb +
            weight_rf * test_rf
        )
        
        print(f"\nEnsemble Test Predictions Shape: {ensemble_test.shape}")
        print(f"Weights: CB:{weight_cb:.2f} | XGB:{weight_xgb:.2f} | RF:{weight_rf:.2f}")
        
        return ensemble_test
    
    def optimize_thresholds_oof(self, model_names=None, threshold_range=None, cv_folds=5):
        """
        Optimize prediction thresholds using out-of-fold predictions.
        For each fold, find the threshold that maximizes F1-score.
        Use the mean threshold across folds for final predictions.
        
        Args:
            model_names: List of model names to optimize ('catboost', 'xgboost', 'random_forest')
            threshold_range: List of thresholds to try (default: 0.1 to 0.9 in 0.05 steps)
            cv_folds: Number of CV folds
        
        Returns:
            Dictionary with optimal thresholds and F1-scores for each model
        """
        if not self.oof_predictions:
            print("No OOF predictions found. Run train_models(use_cv=True) first.")
            return None
        
        if model_names is None:
            model_names = ['catboost', 'xgboost', 'random_forest']
        
        if threshold_range is None:
            threshold_range = np.arange(0.1, 0.95, 0.05)
        
        print("\n" + "=" * 70)
        print("THRESHOLD OPTIMIZATION (OOF PREDICTIONS)")
        print("=" * 70)
        
        results = {}
        
        for model_name in model_names:
            if model_name not in self.oof_predictions:
                print(f"\nWarning: OOF predictions not found for {model_name}")
                continue
            
            print(f"\n{'=' * 70}")
            print(f"Optimizing threshold for: {model_name.upper()}")
            print(f"{'=' * 70}")
            
            oof_proba = self.oof_predictions[model_name]
            y_true = self.y_train.values
            
            # For each threshold, calculate F1-score
            threshold_scores = []
            
            for threshold in threshold_range:
                oof_preds = (oof_proba[:, 1] >= threshold).astype(int)
                f1 = f1_score(y_true, oof_preds, average='macro')
                threshold_scores.append((threshold, f1))
            
            # Find best threshold
            best_threshold, best_f1 = max(threshold_scores, key=lambda x: x[1])
            
            print(f"Best Threshold: {best_threshold:.2f}")
            print(f"Best F1-Score: {best_f1:.4f}")
            print(f"\nThreshold vs F1-Score (selected thresholds):")
            for threshold, f1 in sorted(threshold_scores[::4]):  # Show every 4th threshold
                marker = " <-- BEST" if threshold == best_threshold else ""
                print(f"  Threshold {threshold:.2f}: F1 = {f1:.4f}{marker}")
            
            results[model_name] = {
                'best_threshold': best_threshold,
                'best_f1': best_f1,
                'threshold_scores': threshold_scores
            }
            
            self.optimal_thresholds[model_name] = best_threshold
            self.mean_thresholds[model_name] = best_threshold  # For OOF, we use the single best
        
        print("\n" + "=" * 70)
        print("SUMMARY: OPTIMAL THRESHOLDS")
        print("=" * 70)
        for model_name, result in results.items():
            print(f"{model_name.upper():15} | Threshold: {result['best_threshold']:.2f} | F1: {result['best_f1']:.4f}")
        
        return results
    
    def optimize_ensemble_threshold_oof(self, weights=None, threshold_range=None):
        """
        Optimize threshold for ensemble predictions using OOF predictions.
        
        Args:
            weights: Tuple of (catboost, xgboost, random_forest) weights
            threshold_range: List of thresholds to try
        
        Returns:
            Dictionary with optimal threshold and F1-score
        """
        if not self.oof_predictions:
            print("No OOF predictions found. Run train_models(use_cv=True) first.")
            return None
        
        if weights is None:
            if not hasattr(self, 'best_ensemble_weights'):
                print("No ensemble weights found. Run create_ensemble_predictions() first.")
                return None
            weights = self.best_ensemble_weights
        
        if threshold_range is None:
            threshold_range = np.arange(0.1, 0.95, 0.05)
        
        weight_cb, weight_xgb, weight_rf = weights
        
        # Create weighted ensemble OOF predictions
        oof_cb = self.oof_predictions['catboost']
        oof_xgb = self.oof_predictions['xgboost']
        oof_rf = self.oof_predictions['random_forest']
        
        ensemble_oof = (
            weight_cb * oof_cb +
            weight_xgb * oof_xgb +
            weight_rf * oof_rf
        )
        
        y_true = self.y_train.values
        
        # Find best threshold
        threshold_scores = []
        for threshold in threshold_range:
            ensemble_preds = (ensemble_oof[:, 1] >= threshold).astype(int)
            f1 = f1_score(y_true, ensemble_preds, average='macro')
            threshold_scores.append((threshold, f1))
        
        best_threshold, best_f1 = max(threshold_scores, key=lambda x: x[1])
        
        print("\n" + "=" * 70)
        print("ENSEMBLE THRESHOLD OPTIMIZATION (OOF PREDICTIONS)")
        print("=" * 70)
        print(f"Weights: CB:{weight_cb:.2f} | XGB:{weight_xgb:.2f} | RF:{weight_rf:.2f}")
        print(f"Best Threshold: {best_threshold:.2f}")
        print(f"Best F1-Score: {best_f1:.4f}")
        print(f"\nThreshold vs F1-Score (selected thresholds):")
        for threshold, f1 in sorted(threshold_scores[::4]):
            marker = " <-- BEST" if threshold == best_threshold else ""
            print(f"  Threshold {threshold:.2f}: F1 = {f1:.4f}{marker}")
        print("=" * 70)
        
        self.ensemble_optimal_threshold = best_threshold
        
        return {
            'best_threshold': best_threshold,
            'best_f1': best_f1,
            'threshold_scores': threshold_scores
        }
    
    def predict_with_threshold(self, probabilities, threshold=None, model_name='ensemble'):
        """
        Convert probability predictions to class predictions using specified threshold.
        
        Args:
            probabilities: Probability predictions (N, 2) array
            threshold: Threshold to use (if None, uses optimal threshold for model)
            model_name: Name of model for retrieving optimal threshold
        
        Returns:
            Class predictions (0 or 1)
        """
        if threshold is None:
            if model_name == 'ensemble':
                if hasattr(self, 'ensemble_optimal_threshold'):
                    threshold = self.ensemble_optimal_threshold
                else:
                    threshold = 0.5
                    print(f"No ensemble threshold found. Using default: {threshold}")
            else:
                if model_name in self.optimal_thresholds:
                    threshold = self.optimal_thresholds[model_name]
                else:
                    threshold = 0.5
                    print(f"No threshold found for {model_name}. Using default: {threshold}")
        
        predictions = (probabilities[:, 1] >= threshold).astype(int)
        
        return predictions
    
    def train_multi_seed_ensemble(self, seeds=None, ensemble_weights=None, threshold=None):
        """
        Train the ensemble pipeline with multiple random seeds for robust predictions.
        
        Args:
            seeds: List of random seeds to use (default: [42, 2024, 7, 123, 99])
            ensemble_weights: Tuple of (catboost, xgboost, random_forest) weights
            threshold: Threshold for final predictions (default: 0.4)
        
        Returns:
            Dictionary with multi-seed ensemble results
        """
        if seeds is None:
            seeds = [42, 2024, 7, 123, 99]
        
        if ensemble_weights is None:
            ensemble_weights = (0.5, 0.3, 0.2)  # Best from tuning
        
        if threshold is None:
            threshold = 0.4  # Best from threshold optimization
        
        print("\n" + "=" * 70)
        print("MULTI-SEED ENSEMBLE TRAINING")
        print("=" * 70)
        print(f"Seeds: {seeds}")
        print(f"Weights: CB:{ensemble_weights[0]:.2f} | XGB:{ensemble_weights[1]:.2f} | RF:{ensemble_weights[2]:.2f}")
        print(f"Threshold: {threshold:.2f}")
        print("=" * 70)
        
        # Store results for each seed
        seed_results = {}
        all_test_proba = []  # Accumulate test predictions from all seeds
        all_oof_proba = []   # Accumulate OOF predictions from all seeds
        
        for seed_idx, seed in enumerate(seeds, 1):
            print(f"\n--- Seed {seed_idx}/{len(seeds)}: {seed} ---")
            
            # Create a new model instance for this seed
            seed_model = CreditRiskModel()
            
            # Load and preprocess data (same data, different seed for training)
            seed_model.X_train = self.X_train.copy()
            seed_model.X_test = self.X_test.copy()
            seed_model.y_train = self.y_train.copy()
            if hasattr(self, 'train_ids'):
                seed_model.train_ids = self.train_ids
            if hasattr(self, 'test_ids'):
                seed_model.test_ids = self.test_ids
            seed_model.feature_columns = self.feature_columns
            seed_model.label_encoders = self.label_encoders.copy()
            
            # Train models with this seed
            self._train_with_seed(seed_model, seed, cv_folds=5)
            
            # Create ensemble predictions for this seed
            if ('catboost' in seed_model.oof_predictions and 
                'xgboost' in seed_model.oof_predictions and 
                'random_forest' in seed_model.oof_predictions):
                
                # OOF predictions
                oof_cb = seed_model.oof_predictions['catboost']
                oof_xgb = seed_model.oof_predictions['xgboost']
                oof_rf = seed_model.oof_predictions['random_forest']
                
                ensemble_oof = (
                    ensemble_weights[0] * oof_cb +
                    ensemble_weights[1] * oof_xgb +
                    ensemble_weights[2] * oof_rf
                )
                
                # Test predictions
                test_cb = seed_model.test_predictions['catboost']
                test_xgb = seed_model.test_predictions['xgboost']
                test_rf = seed_model.test_predictions['random_forest']
                
                ensemble_test = (
                    ensemble_weights[0] * test_cb +
                    ensemble_weights[1] * test_xgb +
                    ensemble_weights[2] * test_rf
                )
                
                # Evaluate on OOF
                oof_preds = (ensemble_oof[:, 1] >= threshold).astype(int)
                f1_oof = f1_score(self.y_train, oof_preds, average='macro')
                
                print(f"  OOF F1-Score: {f1_oof:.4f}")
                
                seed_results[seed] = {
                    'f1_score': f1_oof,
                    'oof_proba': ensemble_oof,
                    'test_proba': ensemble_test
                }
                
                all_oof_proba.append(ensemble_oof)
                all_test_proba.append(ensemble_test)
        
        # Average predictions across all seeds
        print(f"\n{'=' * 70}")
        print("MULTI-SEED ENSEMBLE RESULTS")
        print(f"{'=' * 70}")
        
        if all_test_proba:
            # Average OOF and test predictions
            avg_oof_proba = np.mean(all_oof_proba, axis=0)
            avg_test_proba = np.mean(all_test_proba, axis=0)
            
            # Evaluate averaged OOF
            avg_oof_preds = (avg_oof_proba[:, 1] >= threshold).astype(int)
            avg_f1 = f1_score(self.y_train, avg_oof_preds, average='macro')
            
            # Calculate statistics across seeds
            seed_f1_scores = [result['f1_score'] for result in seed_results.values()]
            mean_f1 = np.mean(seed_f1_scores)
            std_f1 = np.std(seed_f1_scores)
            
            print(f"\nIndividual Seed F1-Scores:")
            for seed, result in sorted(seed_results.items()):
                print(f"  Seed {seed}: {result['f1_score']:.4f}")
            
            print(f"\nCross-Seed Statistics:")
            print(f"  Mean F1: {mean_f1:.4f}")
            print(f"  Std Dev: {std_f1:.4f}")
            print(f"  Min F1:  {min(seed_f1_scores):.4f}")
            print(f"  Max F1:  {max(seed_f1_scores):.4f}")
            
            print(f"\nAveraged Multi-Seed Ensemble:")
            print(f"  F1-Score: {avg_f1:.4f}")
            print(f"  Test predictions shape: {avg_test_proba.shape}")
            
            # Compare to single-seed baseline
            baseline_f1 = seed_f1_scores[0]
            improvement = (avg_f1 - baseline_f1) * 10000
            print(f"\nImprovement over single seed (seed={seeds[0]}):")
            print(f"  {baseline_f1:.4f} → {avg_f1:.4f}")
            print(f"  Change: {improvement:+.0f} bps")
            
            print("=" * 70)
            
            # Store results
            self.multi_seed_results = {
                'seeds': seeds,
                'weights': ensemble_weights,
                'threshold': threshold,
                'seed_results': seed_results,
                'mean_f1': mean_f1,
                'std_f1': std_f1,
                'avg_oof_proba': avg_oof_proba,
                'avg_test_proba': avg_test_proba,
                'avg_f1': avg_f1
            }
            
            return self.multi_seed_results
        
        else:
            print("Warning: No valid seeds produced ensemble predictions.")
            return None
    
    def _train_with_seed(self, model, seed, cv_folds=5):
        """
        Internal helper: Train models with a specific random seed.
        """
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(model.X_train)
        model.scalers['main'] = scaler
        
        models_to_train = {
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=seed,
                n_jobs=-1
            ),
            'catboost': CatBoostClassifier(
                iterations=100,
                depth=5,
                learning_rate=0.1,
                random_state=seed,
                verbose=False,
                thread_count=-1
            ),
            'xgboost': XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=seed,
                n_jobs=-1,
                eval_metric='logloss'
            )
        }
        
        ensemble_models = {'catboost', 'xgboost', 'random_forest'}
        
        for name, model_obj in models_to_train.items():
            # Capture OOF predictions for ensemble models
            if name in ensemble_models:
                oof_preds = np.zeros((X_train_scaled.shape[0], 2))
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                
                for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train_scaled, model.y_train)):
                    X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
                    y_tr = model.y_train.iloc[train_idx]
                    
                    fold_model = model_obj.__class__(**model_obj.get_params())
                    fold_model.fit(X_tr, y_tr)
                    
                    oof_preds[val_idx] = fold_model.predict_proba(X_val)
                
                model.oof_predictions[name] = oof_preds
            
            # Train final model on all data
            model_obj.fit(X_train_scaled, model.y_train)
            model.models[name] = model_obj
        
        # Generate test predictions
        if model.X_test is not None:
            X_test_scaled = model.scalers['main'].transform(model.X_test)
            for name in ensemble_models:
                if name in model.models:
                    test_proba = model.models[name].predict_proba(X_test_scaled)
                    model.test_predictions[name] = test_proba


def main():
    import os
    
    model = CreditRiskModel()
    
    train_files = ['train.csv', 'train_data.csv', 'training.csv']
    test_files = ['test.csv', 'test_data.csv', 'testing.csv']
    
    train_path = None
    test_path = None
    
    for file in train_files:
        if os.path.exists(file):
            train_path = file
            break
    
    for file in test_files:
        if os.path.exists(file):
            test_path = file
            break
    
    if train_path is None:
        print("=" * 60)
        print("ERROR: Training data file not found!")
        print("=" * 60)
        print("\nPlease:")
        print("1. Download the data using: python download_data.py")
        print("   OR")
        print("2. Run: kaggle competitions download -c adikara-2025-indonesia-kredit-macet")
        print("3. Extract the ZIP file")
        print("4. Make sure train.csv is in the current directory")
        print("\nAlternatively, specify the path manually:")
        print("  model.load_data('path/to/train.csv', 'path/to/test.csv')")
        return
    
    print("=" * 60)
    print("Credit Risk Prediction Pipeline")
    print("=" * 60)
    
    if test_path:
        model.load_data(train_path, test_path)
    else:
        print("Warning: Test file not found. Will only train the model.")
        model.load_data(train_path)
    
    model.explore_data()
    model.preprocess_data(target_col='status_gagal_bayar', id_col='id_transaksi')
    model.feature_engineering()
    model.train_models(use_cv=True, cv_folds=5)
    
    if test_path:
        predictions = model.predict(return_proba=False)
        model.save_predictions(predictions, 'submission.csv', id_col='id_transaksi')
        print("\n" + "=" * 60)
        print("Pipeline completed successfully!")
        print("Submission file saved as: submission.csv")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("Model training completed!")
        print("To make predictions, provide test.csv and run predict_ensemble()")
        print("=" * 60)


if __name__ == "__main__":
    main()