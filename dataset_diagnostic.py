#!/usr/bin/env python
"""
Comprehensive Dataset Diagnostic Report
Analyzes train.csv without any preprocessing or modeling
"""
import pandas as pd
import numpy as np
from scipy.stats import skew
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train.csv')

print("\n" + "=" * 100)
print("COMPREHENSIVE DATASET DIAGNOSTIC REPORT")
print("=" * 100)

# ============================================================================
# 1. COLUMN NAMES AND DATA TYPES
# ============================================================================
print("\n" + "=" * 100)
print("1. COLUMN NAMES AND DATA TYPES")
print("=" * 100)

print(f"\nDataset Shape: {train_df.shape[0]} rows × {train_df.shape[1]} columns")
print("\nColumn List:")
print("-" * 100)

for i, col in enumerate(train_df.columns, 1):
    dtype = train_df[col].dtype
    non_null_count = train_df[col].count()
    null_count = train_df[col].isnull().sum()
    
    # Determine column type
    if pd.api.types.is_numeric_dtype(dtype):
        col_type = "Numerical (int)" if pd.api.types.is_integer_dtype(dtype) else "Numerical (float)"
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        col_type = "DateTime"
    elif pd.api.types.is_bool_dtype(dtype):
        col_type = "Boolean"
    else:
        col_type = "Categorical/Text"
    
    print(f"{i:2d}. {col:30s} | Type: {col_type:25s} | Non-Null: {non_null_count:6d} | Null: {null_count:6d}")

# ============================================================================
# 2. MISSING VALUES
# ============================================================================
print("\n" + "=" * 100)
print("2. MISSING VALUES ANALYSIS")
print("=" * 100)

missing_df = pd.DataFrame({
    'Column': train_df.columns,
    'Missing_Count': train_df.isnull().sum(),
    'Missing_Percent': (train_df.isnull().sum() / len(train_df) * 100).round(2)
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(missing_df) > 0:
    print("\nColumns with Missing Values:")
    print("-" * 100)
    for idx, row in missing_df.iterrows():
        print(f"  {row['Column']:30s} | {row['Missing_Count']:6d} missing ({row['Missing_Percent']:6.2f}%)")
else:
    print("\nNo missing values detected in the dataset!")

# ============================================================================
# 3. TARGET COLUMN IDENTIFICATION
# ============================================================================
print("\n" + "=" * 100)
print("3. TARGET COLUMN IDENTIFICATION")
print("=" * 100)

# Look for common target column names
target_candidates = ['target', 'label', 'y', 'status_gagal_bayar', 'class', 'outcome']
target_col = None
for candidate in target_candidates:
    if candidate in train_df.columns:
        target_col = candidate
        break

if target_col is None:
    # Try to find the most likely target (binary or categorical column)
    print("\nNo standard target column name found. Analyzing columns for likely targets:")
    for col in train_df.columns:
        unique_count = train_df[col].nunique()
        if 2 <= unique_count <= 20 and train_df[col].dtype == 'object' or pd.api.types.is_integer_dtype(train_df[col]):
            print(f"  Candidate: {col:30s} ({unique_count} unique values)")
else:
    print(f"\nTarget Column: {target_col}")
    print(f"  Unique Values: {train_df[target_col].nunique()}")
    print(f"  Value Counts:")
    for val, count in train_df[target_col].value_counts().items():
        pct = count / len(train_df) * 100
        print(f"    {str(val):20s}: {count:6d} ({pct:6.2f}%)")

# ============================================================================
# 4. CONSTANT AND NEAR-CONSTANT VALUES
# ============================================================================
print("\n" + "=" * 100)
print("4. CONSTANT AND NEAR-CONSTANT VALUES")
print("=" * 100)

print("\nAnalyzing for constant and near-constant columns...")
constant_cols = []
near_constant_cols = []

for col in train_df.columns:
    unique_count = train_df[col].nunique()
    
    if unique_count == 1:
        constant_cols.append(col)
        print(f"  CONSTANT: {col:30s} (only 1 unique value: {train_df[col].iloc[0]})")
    
    elif unique_count <= 3 and len(train_df) > 100:
        # Near-constant: very few unique values
        near_constant_cols.append(col)
        print(f"  NEAR-CONSTANT: {col:30s} ({unique_count} unique values)")
        for val, count in train_df[col].value_counts().head(3).items():
            pct = count / len(train_df) * 100
            print(f"      {str(val):20s}: {count:6d} ({pct:6.2f}%)")

if not constant_cols and not near_constant_cols:
    print("  No constant or near-constant columns detected!")

# ============================================================================
# 5. NUMERICAL COLUMNS ANALYSIS
# ============================================================================
print("\n" + "=" * 100)
print("5. NUMERICAL COLUMNS - SUMMARY STATISTICS")
print("=" * 100)

numeric_cols = train_df.select_dtypes(include=[np.number]).columns

print(f"\nFound {len(numeric_cols)} numerical columns:\n")
print("-" * 140)
print(f"{'Column':30s} | {'Count':>8s} | {'Mean':>12s} | {'Std':>12s} | {'Min':>12s} | {'Max':>12s} | {'Skewness':>10s}")
print("-" * 140)

for col in numeric_cols:
    count = train_df[col].count()
    mean_val = train_df[col].mean()
    std_val = train_df[col].std()
    min_val = train_df[col].min()
    max_val = train_df[col].max()
    skewness = skew(train_df[col].dropna())
    
    skew_label = ""
    if abs(skewness) > 2:
        skew_label = " (HIGHLY SKEWED)"
    elif abs(skewness) > 1:
        skew_label = " (MODERATELY SKEWED)"
    
    print(f"{col:30s} | {count:8d} | {mean_val:12.2f} | {std_val:12.2f} | {min_val:12.2f} | {max_val:12.2f} | {skewness:10.3f}{skew_label}")

# ============================================================================
# 6. CATEGORICAL COLUMNS ANALYSIS
# ============================================================================
print("\n" + "=" * 100)
print("6. CATEGORICAL COLUMNS - VALUE DISTRIBUTION")
print("=" * 100)

categorical_cols = train_df.select_dtypes(include=['object']).columns

print(f"\nFound {len(categorical_cols)} categorical columns:\n")

for col in categorical_cols:
    unique_count = train_df[col].nunique()
    print(f"\n{col} ({unique_count} unique values):")
    print("-" * 80)
    
    # Show all if <= 10 unique, otherwise show top 10
    display_count = min(unique_count, 10) if unique_count <= 20 else 10
    
    for val, count in train_df[col].value_counts().head(display_count).items():
        pct = count / len(train_df) * 100
        bar = "█" * int(pct / 2)
        print(f"  {str(val):25s} | {count:6d} ({pct:6.2f}%) {bar}")
    
    if unique_count > display_count:
        print(f"  ... and {unique_count - display_count} more unique values")
    
    # Flag high cardinality
    if unique_count > len(train_df) * 0.5:
        print(f"  ⚠️  HIGH CARDINALITY: {unique_count} unique values ({unique_count/len(train_df)*100:.1f}% of rows)")

# ============================================================================
# 7. DATE/TIME COLUMNS
# ============================================================================
print("\n" + "=" * 100)
print("7. DATE/TIME COLUMN DETECTION")
print("=" * 100)

datetime_cols = train_df.select_dtypes(include=['datetime64']).columns
text_cols = train_df.select_dtypes(include=['object']).columns

detected_dates = []

# Check already-recognized datetime columns
if len(datetime_cols) > 0:
    print(f"\nAlready identified datetime columns: {list(datetime_cols)}")
    detected_dates.extend(datetime_cols)

# Try to identify date-like text columns
print("\nScanning text columns for date patterns...")
date_patterns = ['date', 'time', 'datetime', 'tanggal', 'waktu']

for col in text_cols:
    col_lower = col.lower()
    if any(pattern in col_lower for pattern in date_patterns):
        print(f"  {col:30s} (name suggests date/time)")
        detected_dates.append(col)
        
        # Try to parse a sample
        try:
            sample = train_df[col].dropna().iloc[0]
            print(f"    Sample value: {sample}")
        except:
            pass

if not detected_dates:
    print("\nNo obvious date/time columns detected.")
else:
    print(f"\nPotential date/time columns: {detected_dates}")

# ============================================================================
# 8. POTENTIAL LEAKAGE DETECTION
# ============================================================================
print("\n" + "=" * 100)
print("8. POTENTIAL LEAKAGE DETECTION")
print("=" * 100)

if target_col:
    print(f"\nAnalyzing potential leakage with target: {target_col}")
    print("-" * 100)
    
    leakage_detected = []
    
    for col in train_df.columns:
        if col == target_col or col.lower() in ['id', 'id_transaksi', 'index']:
            continue
        
        # Check if column is ID-like (too many unique values, all unique)
        unique_count = train_df[col].nunique()
        if unique_count == len(train_df):
            print(f"  ⚠️  ID-LIKE: {col:30s} (all {unique_count} values are unique)")
            leakage_detected.append(f"ID-like: {col}")
        
        # Check for near-perfect correlation with target (if both numeric)
        if pd.api.types.is_numeric_dtype(train_df[col]) and pd.api.types.is_numeric_dtype(train_df[target_col]):
            correlation = train_df[col].corr(train_df[target_col])
            if abs(correlation) > 0.95:
                print(f"  ⚠️  HIGH CORRELATION WITH TARGET: {col:30s} (r = {correlation:.4f})")
                leakage_detected.append(f"High correlation: {col}")
    
    if not leakage_detected:
        print("  No obvious leakage detected in preliminary scan.")
else:
    print("\nTarget column not identified - skipping correlation analysis.")

# ============================================================================
# 9. ID COLUMN DETECTION
# ============================================================================
print("\n" + "=" * 100)
print("9. ID COLUMN DETECTION")
print("=" * 100)

id_cols = []
for col in train_df.columns:
    col_lower = col.lower()
    if any(pattern in col_lower for pattern in ['id', 'index', 'seq', 'pk']):
        unique_count = train_df[col].nunique()
        if unique_count == len(train_df) or unique_count >= len(train_df) * 0.95:
            print(f"  Likely ID: {col:30s} ({unique_count} unique out of {len(train_df)} rows)")
            id_cols.append(col)

if not id_cols:
    print("  No obvious ID columns detected.")

# ============================================================================
# 10. SKEWNESS ANALYSIS
# ============================================================================
print("\n" + "=" * 100)
print("10. SKEWNESS ANALYSIS (NUMERICAL COLUMNS)")
print("=" * 100)

skew_analysis = []
for col in numeric_cols:
    skewness = skew(train_df[col].dropna())
    skew_analysis.append((col, skewness))

skew_analysis.sort(key=lambda x: abs(x[1]), reverse=True)

print("\nColumns sorted by absolute skewness:\n")
print("-" * 80)
print(f"{'Column':30s} | {'Skewness':>10s} | {'Interpretation':40s}")
print("-" * 80)

for col, skewness in skew_analysis:
    if abs(skewness) < 0.5:
        interpretation = "Fairly symmetric"
    elif abs(skewness) < 1:
        interpretation = "Moderately skewed"
    elif abs(skewness) < 2:
        interpretation = "Highly skewed"
    else:
        interpretation = "EXTREMELY skewed ⚠️"
    
    print(f"{col:30s} | {skewness:10.3f} | {interpretation:40s}")

# ============================================================================
# 11. OVERALL DATASET SUMMARY
# ============================================================================
print("\n" + "=" * 100)
print("11. OVERALL DATASET SUMMARY")
print("=" * 100)

print(f"""
Dataset Overview:
  • Rows: {train_df.shape[0]:,}
  • Columns: {train_df.shape[1]}
  • Numerical Columns: {len(numeric_cols)}
  • Categorical Columns: {len(categorical_cols)}
  • DateTime Columns: {len(datetime_cols)}
  
Data Quality:
  • Total cells: {train_df.shape[0] * train_df.shape[1]:,}
  • Missing values: {train_df.isnull().sum().sum():,} ({train_df.isnull().sum().sum() / (train_df.shape[0] * train_df.shape[1]) * 100:.2f}%)
  • Completeness: {(1 - train_df.isnull().sum().sum() / (train_df.shape[0] * train_df.shape[1])) * 100:.2f}%
  
Column Types:
  • ID-like columns: {len(id_cols)}
  • Constant columns: {len(constant_cols)}
  • Near-constant columns: {len(near_constant_cols)}
  • Highly skewed columns: {sum(1 for _, sk in skew_analysis if abs(sk) > 2)}
""")

# ============================================================================
# 12. DATASET CHARACTERIZATION
# ============================================================================
print("\n" + "=" * 100)
print("12. DATASET CHARACTERIZATION")
print("=" * 100)

# Create a simple characterization
characteristics = []

if len(numeric_cols) > len(categorical_cols):
    characteristics.append("primarily numerical")
else:
    characteristics.append("mixed numerical-categorical")

if train_df.isnull().sum().sum() > len(train_df) * 0.05:
    characteristics.append("with moderate missing data")
elif train_df.isnull().sum().sum() > 0:
    characteristics.append("with sparse missing data")
else:
    characteristics.append("with no missing values")

if target_col:
    unique_target = train_df[target_col].nunique()
    if unique_target == 2:
        characteristics.append("for binary classification")
    elif unique_target <= 20:
        characteristics.append(f"for {unique_target}-class classification")
    else:
        characteristics.append("for regression")

characterization = "This is a " + ", ".join(characteristics) + " dataset."

print(f"\n{characterization}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 100)
print("END OF DIAGNOSTIC REPORT")
print("=" * 100 + "\n")
