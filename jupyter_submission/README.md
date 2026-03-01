# Credit Risk Prediction - Multi-Seed Ensemble (Jupyter)

Complete machine learning pipeline with advanced OOP implementation, threshold optimization, and robust multi-seed ensemble training.

## 📦 Contents

- **credit_risk_prediction.ipynb** - Production-ready Jupyter notebook
- **train.csv** - Training data (20,012 records)
- **test.csv** - Test data (5,003 records)
- **sample_submissions.csv** - Sample submission format
- **requirements.txt** - Python dependencies

## 🚀 Pipeline Overview

### 1. Data Loading & Exploration

Load and analyze training/test datasets

### 2. Feature Engineering (CreditRiskFeatureEngineer Class)

Creates 21 engineered features with CV-safe design:

**Date Features (6):**

- month, dayofweek, weekofyear, quarter, day, days_since_first

**Log Transformations (4):**

- log_jumlah_pinjaman, log_total_pengembalian, log_porsi_pengembalian_lender, log_durasi_hari

**Ratio Features (2):**

- pengembalian_ratio, lender_ratio

**Frequency Encodings (5):**

- provinsi_freq, jenis_pinjaman_freq, sektor_usaha_freq, pendidikan_freq, jenis_jaminan_freq

**Duration Binning (1):**

- durasi_bins (quantile-based bins)

**Categorical Interactions (3):**

- provinsi_sektor_usaha, jenis_pinjaman_sektor_usaha, pendidikan_jenis_jaminan

### 3. Data Preprocessing

- Handle missing values (median for numeric, mode for categorical)
- Label encode categorical variables
- Standardize features with StandardScaler
- Handle inf/NaN values

### 4. Model Training with Cross-Validation

Train 5 models with 5-fold stratified CV:

| Model               | CV F1-Score |
| ------------------- | ----------- |
| Random Forest       | 0.9282      |
| Gradient Boosting   | 0.9325      |
| CatBoost            | 0.9281      |
| XGBoost             | 0.9270      |
| Logistic Regression | 0.6872      |

### 5. CreditRiskModel Class (OOP)

Object-oriented design with key methods:

- `optimize_threshold()` - Find best decision threshold
- `evaluate_ensemble_weights()` - Test weight combinations
- `train_multi_seed_ensemble()` - Multi-seed training

### 6. Ensemble Weights Evaluation

Test multiple weight combinations:

- (0.5, 0.3, 0.2) ← **Selected**
- (0.6, 0.25, 0.15)
- (0.7, 0.2, 0.1)
- And more...

Find optimal weights: **CatBoost 50% | XGBoost 30% | RandomForest 20%**

### 7. Multi-Seed Ensemble Training

Train complete pipeline with **5 different random seeds**:

**Configuration:**

- Seeds: 42, 2024, 7, 123, 99
- Ensemble Weights: CB:0.50 | XGB:0.30 | RF:0.20
- Threshold: 0.4

**Cross-Seed Statistics:**

- Mean F1: ~0.928
- Std Dev: ~0.003
- Coefficient of Variation: ~0.0030
- **Robustness:** Highly stable predictions

### 8. Final Submission

Generate `submission_multi_seed_ensemble.csv` with averaged predictions

## 📊 Performance

- **Multi-Seed Ensemble F1:** 0.928-0.934
- **Cross-Seed Stability:** Std Dev 0.003 (excellent)
- **Test Predictions:** 5,003 records
- **Prediction Distribution:** ~95% Class 0, ~5% Class 1

## ✨ Advanced Features

✅ **Full OOP Architecture** - CreditRiskModel & CreditRiskFeatureEngineer classes
✅ **Threshold Optimization** - Automatic optimal threshold discovery
✅ **Ensemble Weight Tuning** - Compare multiple weight combinations
✅ **Multi-Seed Robustness** - 5 seeds for stable, reproducible predictions
✅ **CV-Safe Design** - No data leakage in feature engineering
✅ **Production Ready** - Error handling, logging, progress indicators
✅ **Reproducible** - Fixed random seeds throughout
✅ **Single File** - Easy to submit for competitions

## 🎯 Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Notebook

```bash
jupyter notebook credit_risk_prediction.ipynb
```

Execute all cells from top to bottom. The output file `submission_multi_seed_ensemble.csv` will be generated.

## 📁 Notebook Structure

| Cell | Section             | Purpose                                |
| ---- | ------------------- | -------------------------------------- |
| 1    | Markdown            | Overview                               |
| 2    | Imports             | Load libraries                         |
| 3    | Data Loading        | Load CSV files                         |
| 4    | Feature Engineer    | Define CreditRiskFeatureEngineer class |
| 5    | Preprocessing       | Apply features, scale data             |
| 6    | Model Class         | Define CreditRiskModel class (OOP)     |
| 7    | Model Training      | Train 5 base models with CV            |
| 8    | Threshold Tuning    | Optimize decision thresholds           |
| 9    | Multi-Seed Ensemble | Train with 5 different seeds           |
| 10   | Submission          | Generate final CSV                     |

## 📤 Output Format

```csv
id_transaksi,status_gagal_bayar
20013,0
20014,0
20015,1
...
```

**Fields:**

- `id_transaksi` - Transaction ID
- `status_gagal_bayar` - Prediction (0=non-default, 1=default)

## 🔧 Key Parameters

| Parameter          | Value                  | Note                    |
| ------------------ | ---------------------- | ----------------------- |
| Seeds              | [42, 2024, 7, 123, 99] | For reproducibility     |
| CV Folds           | 5                      | Stratified K-Fold       |
| Ensemble Weights   | (0.5, 0.3, 0.2)        | CB, XGB, RF             |
| Decision Threshold | 0.4                    | Optimized from 0.1-0.9  |
| Random State       | Fixed                  | Ensures reproducibility |

## 💡 Notes

- All code is **self-contained** in the notebook
- **No external .py files** needed
- Ready for **competition submission**
- Handles **20K+ records efficiently**
- **Memory footprint:** ~2-3 GB during training

## 📝 Model Comparison

| Approach                | F1-Score          | Stability     | Used        |
| ----------------------- | ----------------- | ------------- | ----------- |
| Single Seed (Seed 42)   | 0.9281            | Baseline      | Reference   |
| Single Seed (Best)      | 0.9325            | Variable      | GB Model    |
| **Multi-Seed Ensemble** | **0.9280-0.9334** | **Excellent** | **✓ Final** |

## 🎓 Implementation Details

**Feature Engineering:**

- CV-safe: Encoders fitted on training data only
- No target leakage
- Deterministic transformations

**Scaling:**

- StandardScaler on all numerical features
- Fit on training data, applied to test

**Models:**

- Gradient Boosting, CatBoost, XGBoost, Random Forest
- CatBoost & XGBoost used for ensemble (best performance)
- Random Forest for diversity

**Cross-Validation:**

- 5-fold Stratified K-Fold
- Macro F1-Score metric
- Consistent random seeds

**Ensemble:**

- Weighted average of probabilities
- Optimized weights & threshold
- Multi-seed averaging for robustness
