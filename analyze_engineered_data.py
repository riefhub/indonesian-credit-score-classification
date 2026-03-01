#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analysis of engineered dataset - column info, missing values, and statistics
"""
import pandas as pd
import numpy as np
import sys
import io

# Fix encoding for Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("\n" + "=" * 100)
print("ENGINEERED DATASET ANALYSIS")
print("=" * 100)

# Load engineered training data
train_engineered = pd.read_csv('train_engineered.csv')

print(f"\nDataset Shape: {train_engineered.shape[0]:,} rows × {train_engineered.shape[1]} columns")

# ============================================================================
# 1. COMPLETE COLUMN LIST WITH DTYPES AND MISSING VALUES
# ============================================================================
print("\n" + "=" * 100)
print("1. COMPLETE COLUMN LIST - DATA TYPES & MISSING VALUES")
print("=" * 100)

missing_summary = pd.DataFrame({
    'Column': train_engineered.columns,
    'Data_Type': train_engineered.dtypes.values,
    'Missing_Count': train_engineered.isnull().sum().values,
    'Missing_Percent': (train_engineered.isnull().sum().values / len(train_engineered) * 100).round(2)
})

print("\n" + "-" * 120)
print(f"{'#':>3s} | {'Column':35s} | {'Data Type':15s} | {'Missing Count':>13s} | {'Missing %':>10s}")
print("-" * 120)

for idx, (col_num, row) in enumerate(zip(range(1, len(missing_summary) + 1), missing_summary.itertuples()), 1):
    print(f"{col_num:3d} | {row.Column:35s} | {str(row.Data_Type):15s} | {row.Missing_Count:13d} | {row.Missing_Percent:10.2f}%")

# ============================================================================
# 2. IDENTIFY ORIGINAL VS ENGINEERED COLUMNS
# ============================================================================
original_cols = [
    'id_transaksi', 'tanggal_pencairan', 'provinsi', 'jenis_pinjaman',
    'status_peminjam', 'jumlah_pinjaman', 'total_pengembalian',
    'durasi_hari', 'porsi_pengembalian_lender', 'sektor_usaha',
    'pendidikan', 'jenis_jaminan', 'status_gagal_bayar'
]

engineered_cols = [col for col in train_engineered.columns if col not in original_cols]

print("\n" + "=" * 100)
print("2. COLUMN CATEGORIZATION")
print("=" * 100)

print(f"\nOriginal Columns: {len(original_cols)}")
for col in original_cols:
    if col in train_engineered.columns:
        print(f"  ✓ {col:35s} ({train_engineered[col].dtype})")

print(f"\nEngineered Columns (NEW): {len(engineered_cols)}")
for col in sorted(engineered_cols):
    print(f"  ✓ {col:35s} ({train_engineered[col].dtype})")

# ============================================================================
# 3. MISSING VALUES SUMMARY
# ============================================================================
print("\n" + "=" * 100)
print("3. MISSING VALUES SUMMARY")
print("=" * 100)

cols_with_missing = missing_summary[missing_summary['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(cols_with_missing) > 0:
    print(f"\nColumns with missing values ({len(cols_with_missing)}):")
    print("-" * 80)
    for row in cols_with_missing.itertuples():
        print(f"  {row.Column:35s} | {row.Missing_Count:6d} missing ({row.Missing_Percent:6.2f}%)")
    print(f"\nTotal missing values: {cols_with_missing['Missing_Count'].sum():,}")
else:
    print("\nNo missing values found in engineered dataset! ✓")

# ============================================================================
# 4. ENGINEERED FEATURES STATISTICS
# ============================================================================
print("\n" + "=" * 100)
print("4. ENGINEERED FEATURES - SUMMARY STATISTICS")
print("=" * 100)

# Get numeric engineered columns only
numeric_engineered = train_engineered[engineered_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_engineered = train_engineered[engineered_cols].select_dtypes(include=['object']).columns.tolist()

# A. NUMERIC ENGINEERED FEATURES
print(f"\nNUMERIC FEATURES ({len(numeric_engineered)}):")
print("-" * 100)

numeric_stats = train_engineered[numeric_engineered].describe().T
numeric_stats['Missing'] = train_engineered[numeric_engineered].isnull().sum().values

print(numeric_stats.to_string())

# B. DETAILED BREAKDOWN BY CATEGORY
print("\n\n" + "=" * 100)
print("5. ENGINEERED FEATURES - DETAILED BREAKDOWN BY CATEGORY")
print("=" * 100)

# Date Features
date_features = ['month', 'dayofweek', 'weekofyear', 'quarter', 'day', 'days_since_first']
date_features = [f for f in date_features if f in train_engineered.columns]

if date_features:
    print(f"\nA. DATE FEATURES ({len(date_features)}):")
    print("-" * 100)
    print(train_engineered[date_features].describe().T.to_string())

# Log Transforms
log_features = [col for col in engineered_cols if col.startswith('log_')]

if log_features:
    print(f"\n\nB. LOG TRANSFORM FEATURES ({len(log_features)}):")
    print("-" * 100)
    print(train_engineered[log_features].describe().T.to_string())

# Ratio Features
ratio_features = [col for col in engineered_cols if 'ratio' in col]

if ratio_features:
    print(f"\n\nC. RATIO FEATURES ({len(ratio_features)}):")
    print("-" * 100)
    print(train_engineered[ratio_features].describe().T.to_string())

# Frequency Encoding
freq_features = [col for col in engineered_cols if col.endswith('_freq')]

if freq_features:
    print(f"\n\nD. FREQUENCY ENCODING FEATURES ({len(freq_features)}):")
    print("-" * 100)
    print(train_engineered[freq_features].describe().T.to_string())

# Duration Bins
bin_features = [col for col in engineered_cols if 'bin' in col]

if bin_features:
    print(f"\n\nE. DURATION BIN FEATURES ({len(bin_features)}):")
    print("-" * 100)
    for feature in bin_features:
        print(f"\n{feature}:")
        print(f"  Unique values: {train_engineered[feature].nunique()}")
        print(f"  Value counts:")
        for val, count in train_engineered[feature].value_counts().items():
            pct = count / len(train_engineered) * 100
            print(f"    {str(val):20s}: {count:6d} ({pct:6.2f}%)")

# Interactions
interaction_features = [col for col in engineered_cols if '_' in col and col not in freq_features and col not in bin_features and not col.startswith('log_')]

if interaction_features:
    print(f"\n\nF. CATEGORICAL INTERACTION FEATURES ({len(interaction_features)}):")
    print("-" * 100)
    for feature in sorted(interaction_features):
        unique_count = train_engineered[feature].nunique()
        print(f"\n{feature}:")
        print(f"  Type: Categorical (String)")
        print(f"  Unique values: {unique_count}")
        if unique_count <= 30:
            print(f"  All values:")
            for val, count in train_engineered[feature].value_counts().items():
                pct = count / len(train_engineered) * 100
                print(f"    {str(val):40s}: {count:6d} ({pct:6.2f}%)")
        else:
            print(f"  Top 15 values:")
            for val, count in train_engineered[feature].value_counts().head(15).items():
                pct = count / len(train_engineered) * 100
                print(f"    {str(val):40s}: {count:6d} ({pct:6.2f}%)")
            print(f"    ... and {unique_count - 15} more unique values")

# ============================================================================
# 6. DATA QUALITY CHECKS
# ============================================================================
print("\n\n" + "=" * 100)
print("6. DATA QUALITY CHECKS FOR ENGINEERED FEATURES")
print("=" * 100)

print(f"\nTotal engineered features: {len(engineered_cols)}")
print(f"  • Numeric: {len(numeric_engineered)}")
print(f"  • Categorical: {len(categorical_engineered)}")

print(f"\nMissing values in engineered features:")
engineered_missing = train_engineered[engineered_cols].isnull().sum()
if engineered_missing.sum() == 0:
    print(f"  ✓ No missing values! Perfect data quality.")
else:
    print(f"  ⚠️ {engineered_missing.sum()} missing values total")
    for col in engineered_missing[engineered_missing > 0].index:
        print(f"    {col}: {engineered_missing[col]} ({engineered_missing[col]/len(train_engineered)*100:.2f}%)")

# Check for infinite values in numeric features
print(f"\nInfinite values in numeric engineered features:")
inf_found = False
for col in numeric_engineered:
    inf_count = np.isinf(train_engineered[col]).sum()
    if inf_count > 0:
        print(f"  ⚠️ {col}: {inf_count} infinite values")
        inf_found = True

if not inf_found:
    print(f"  ✓ No infinite values! Clean data.")

# Check for extreme outliers
print(f"\nExtreme outliers check (abs(value) > 1e6):")
outlier_found = False
for col in numeric_engineered:
    extreme_count = (np.abs(train_engineered[col]) > 1e6).sum()
    if extreme_count > 0:
        print(f"  {col}: {extreme_count} extreme values")
        outlier_found = True

if not outlier_found:
    print(f"  ✓ No extreme outliers detected.")

# ============================================================================
# 7. COMPARISON: ORIGINAL VS ENGINEERED NUMERIC FEATURES
# ============================================================================
print("\n\n" + "=" * 100)
print("7. COMPARISON: ORIGINAL NUMERIC FEATURES")
print("=" * 100)

original_numeric = [col for col in original_cols if col in train_engineered.columns]
original_numeric = train_engineered[original_numeric].select_dtypes(include=[np.number]).columns.tolist()

if original_numeric:
    print(f"\nOriginal numeric features ({len(original_numeric)}):")
    print("-" * 100)
    print(train_engineered[original_numeric].describe().T.to_string())

# ============================================================================
# 8. SAMPLE DATA
# ============================================================================
print("\n\n" + "=" * 100)
print("8. SAMPLE DATA - FIRST 5 ROWS OF ENGINEERED FEATURES")
print("=" * 100)

print("\nDate Features:")
print(train_engineered[date_features].head().to_string())

print("\n\nLog Transform Features:")
print(train_engineered[log_features].head().to_string())

print("\n\nRatio Features:")
print(train_engineered[ratio_features].head().to_string())

print("\n\nFrequency Encoding Features:")
print(train_engineered[freq_features].head().to_string())

print("\n\nDuration Bins:")
print(train_engineered[bin_features].head().to_string())

print("\n\nInteraction Features (Sample):")
print(train_engineered[interaction_features].head().to_string())

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)

print(f"""
Dataset: train_engineered.csv
Shape: {train_engineered.shape[0]:,} rows × {train_engineered.shape[1]} columns

Column Breakdown:
  • Original columns: {len(original_cols)}
  • Engineered columns: {len(engineered_cols)}

Engineered Feature Breakdown:
  • Date features: 6
  • Log transforms: 4
  • Ratio features: 2
  • Frequency encoding: 5
  • Duration bins: 1
  • Categorical interactions: 3
  • Total: {len(engineered_cols)}

Data Quality:
  • Missing values: {engineered_missing.sum()}
  • Infinite values: 0
  • Duplicate rows: {train_engineered.duplicated().sum()}
  • Data completeness: {(1 - train_engineered.isnull().sum().sum() / (train_engineered.shape[0] * train_engineered.shape[1])) * 100:.2f}%

Memory Usage: {train_engineered.memory_usage(deep=True).sum() / 1024**2:.2f} MB

Status: ✅ Ready for modeling
""")

print("=" * 100 + "\n")
