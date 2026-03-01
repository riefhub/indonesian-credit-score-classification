"""
Feature Engineering Module for Credit Risk Dataset
Handles date parsing, transformations, ratio creation, encoding, and interactions
Designed to be CV-safe with no data leakage
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class CreditRiskFeatureEngineer:
    """
    Feature Engineering for Indonesian Credit Risk dataset
    
    All operations are designed to be safe for cross-validation:
    - Frequency encoding computed on the full provided data
    - No target leakage
    - Deterministic transformations
    """
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.feature_log = []
        self.encoders = {}  # Store frequency encoders for test set
        self.durasi_bins = None  # Store bin edges for test set
        self.first_date = None  # Store min date for days_since_first
    
    def log(self, message):
        if self.verbose:
            print(message)
    
    def engineer_features(self, df, is_train=True):
        """
        Main feature engineering pipeline
        
        Args:
            df: Input DataFrame
            is_train: If True, fit and store encoders. If False, use existing encoders.
        
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        self.log("\n" + "=" * 80)
        self.log("FEATURE ENGINEERING PIPELINE")
        self.log("=" * 80)
        
        # 1. Parse dates
        self.log("\n[1/8] Parsing dates...")
        df = self._parse_dates(df, is_train=is_train)
        
        # 2. Create date features
        self.log("[2/8] Creating date features...")
        df = self._create_date_features(df)
        
        # 3. Apply log transformations
        self.log("[3/8] Applying log1p transformations...")
        df = self._apply_log_transforms(df)
        
        # 4. Create ratio features
        self.log("[4/8] Creating ratio features...")
        df = self._create_ratio_features(df)
        
        # 5. Frequency encoding for categoricals
        self.log("[5/8] Creating frequency encoding for categoricals...")
        df = self._frequency_encoding(df, is_train=is_train)
        
        # 6. Create durasi_hari bins
        self.log("[6/8] Creating durasi_hari bins...")
        df = self._create_durasi_bins(df, is_train=is_train)
        
        # 7. Create interaction features
        self.log("[7/8] Creating categorical interactions...")
        df = self._create_interactions(df, is_train=is_train)
        
        # 8. Final summary
        self.log("[8/8] Feature engineering complete!")
        self._print_summary(df)
        
        return df
    
    # ========================================================================
    # 1. DATE PARSING
    # ========================================================================
    def _parse_dates(self, df, is_train=True):
        """Parse tanggal_pencairan as datetime"""
        if 'tanggal_pencairan' in df.columns:
            df['tanggal_pencairan'] = pd.to_datetime(df['tanggal_pencairan'], format='%Y-%m-%d')
            self.log("  ✓ Parsed tanggal_pencairan as datetime")
            
            # Store min date for days_since_first calculation
            if is_train:
                self.first_date = df['tanggal_pencairan'].min()
                self.log(f"    Min date: {self.first_date.date()}")
                self.log(f"    Max date: {df['tanggal_pencairan'].max().date()}")
        
        return df
    
    # ========================================================================
    # 2. DATE FEATURES
    # ========================================================================
    def _create_date_features(self, df):
        """Create features from tanggal_pencairan"""
        if 'tanggal_pencairan' not in df.columns:
            self.log("  ⚠️  tanggal_pencairan not found")
            return df
        
        date_col = df['tanggal_pencairan']
        
        # Month
        df['month'] = date_col.dt.month
        
        # Day of week (0=Monday, 6=Sunday)
        df['dayofweek'] = date_col.dt.dayofweek
        
        # Week of year
        df['weekofyear'] = date_col.dt.isocalendar().week
        
        # Quarter
        df['quarter'] = date_col.dt.quarter
        
        # Day of month
        df['day'] = date_col.dt.day
        
        # Days since first date
        df['days_since_first'] = (date_col - self.first_date).dt.days
        
        self.log("  ✓ Created: month, dayofweek, weekofyear, quarter, day, days_since_first")
        
        return df
    
    # ========================================================================
    # 3. LOG TRANSFORMATIONS
    # ========================================================================
    def _apply_log_transforms(self, df):
        """Apply log1p to highly skewed columns"""
        columns_to_transform = [
            'jumlah_pinjaman',
            'total_pengembalian',
            'porsi_pengembalian_lender',
            'durasi_hari'
        ]
        
        for col in columns_to_transform:
            if col in df.columns:
                # Use log1p to handle zeros
                df[f'log_{col}'] = np.log1p(df[col])
                self.log(f"  ✓ Created: log_{col}")
        
        return df
    
    # ========================================================================
    # 4. RATIO FEATURES
    # ========================================================================
    def _create_ratio_features(self, df):
        """Create ratio features"""
        
        # Pengembalian ratio = total_pengembalian / (jumlah_pinjaman + 1)
        if 'total_pengembalian' in df.columns and 'jumlah_pinjaman' in df.columns:
            df['pengembalian_ratio'] = df['total_pengembalian'] / (df['jumlah_pinjaman'] + 1)
            # Handle inf and nan
            df['pengembalian_ratio'] = df['pengembalian_ratio'].replace([np.inf, -np.inf], 0)
            df['pengembalian_ratio'] = df['pengembalian_ratio'].fillna(0)
            self.log("  ✓ Created: pengembalian_ratio")
        
        # Lender ratio = porsi_pengembalian_lender / (jumlah_pinjaman + 1)
        if 'porsi_pengembalian_lender' in df.columns and 'jumlah_pinjaman' in df.columns:
            df['lender_ratio'] = df['porsi_pengembalian_lender'] / (df['jumlah_pinjaman'] + 1)
            # Handle inf and nan
            df['lender_ratio'] = df['lender_ratio'].replace([np.inf, -np.inf], 0)
            df['lender_ratio'] = df['lender_ratio'].fillna(0)
            self.log("  ✓ Created: lender_ratio")
        
        return df
    
    # ========================================================================
    # 5. FREQUENCY ENCODING (CV-SAFE)
    # ========================================================================
    def _frequency_encoding(self, df, is_train=True):
        """
        Create frequency encoding for categorical columns
        Stores encoding from training set to apply to test set (CV-safe)
        """
        columns_to_encode = [
            'provinsi',
            'jenis_pinjaman',
            'sektor_usaha',
            'pendidikan',
            'jenis_jaminan'
        ]
        
        for col in columns_to_encode:
            if col in df.columns:
                if is_train:
                    # Fit frequency encoding on training data
                    freq_dict = df[col].value_counts(normalize=True).to_dict()
                    self.encoders[f'{col}_freq'] = freq_dict
                else:
                    # Use stored frequency encoding
                    freq_dict = self.encoders.get(f'{col}_freq', {})
                
                # Apply frequency encoding
                df[f'{col}_freq'] = df[col].map(freq_dict).fillna(0)
                self.log(f"  ✓ Created: {col}_freq")
        
        return df
    
    # ========================================================================
    # 6. DURASI BINS (CV-SAFE)
    # ========================================================================
    def _create_durasi_bins(self, df, is_train=True):
        """
        Create binned version of durasi_hari into 4 bins
        Stores bin edges from training set to apply to test set (CV-safe)
        """
        if 'durasi_hari' not in df.columns:
            self.log("  ⚠️  durasi_hari not found")
            return df
        
        if is_train:
            # Create 4 equal-frequency bins on training data
            durasi_filled = df['durasi_hari'].fillna(df['durasi_hari'].median())
            df['durasi_bins'], bin_edges = pd.qcut(
                durasi_filled,
                q=4,
                duplicates='drop',
                retbins=True
            )
            
            # Store bin edges and number of bins for test set
            self.durasi_bins = bin_edges
            num_bins = len(bin_edges) - 1
            
            # Create labels based on actual number of bins
            bin_labels = {0: 'very_short', 1: 'short', 2: 'medium', 3: 'long'}
            labels = [bin_labels.get(i, f'bin_{i}') for i in range(num_bins)]
            
            # Re-create with proper labels
            df['durasi_bins'] = pd.cut(
                durasi_filled,
                bins=self.durasi_bins,
                labels=labels,
                include_lowest=True
            )
            
            self.log(f"  ✓ Created: durasi_bins ({num_bins} quantile-based bins)")
            for i, (lower, upper) in enumerate(zip(self.durasi_bins[:-1], self.durasi_bins[1:]), 1):
                print(f"    Bin {i}: {lower:.1f} to {upper:.1f}")
        else:
            # Apply stored bin edges to test data
            durasi_filled = df['durasi_hari'].fillna(df['durasi_hari'].median())
            num_bins = len(self.durasi_bins) - 1
            bin_labels = {0: 'very_short', 1: 'short', 2: 'medium', 3: 'long'}
            labels = [bin_labels.get(i, f'bin_{i}') for i in range(num_bins)]
            
            df['durasi_bins'] = pd.cut(
                durasi_filled,
                bins=self.durasi_bins,
                labels=labels,
                include_lowest=True
            )
        
        return df
    
    # ========================================================================
    # 7. CATEGORICAL INTERACTIONS (CV-SAFE)
    # ========================================================================
    def _create_interactions(self, df, is_train=True):
        """
        Create categorical interaction features
        Stores interactions from training set (CV-safe)
        """
        interactions = [
            ('provinsi', 'sektor_usaha'),
            ('jenis_pinjaman', 'sektor_usaha'),
            ('pendidikan', 'jenis_jaminan')
        ]
        
        for col1, col2 in interactions:
            if col1 in df.columns and col2 in df.columns:
                interaction_name = f'{col1}_{col2}'
                df[interaction_name] = df[col1] + '_' + df[col2]
                
                if is_train:
                    # Store unique interactions from training
                    self.encoders[f'{interaction_name}_unique'] = df[interaction_name].unique()
                
                self.log(f"  ✓ Created: {interaction_name}")
        
        return df
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    def _print_summary(self, df):
        """Print feature engineering summary"""
        self.log("\n" + "=" * 80)
        self.log("FEATURE ENGINEERING SUMMARY")
        self.log("=" * 80)
        
        original_features = [
            'id_transaksi', 'tanggal_pencairan', 'provinsi', 'jenis_pinjaman',
            'status_peminjam', 'jumlah_pinjaman', 'total_pengembalian',
            'durasi_hari', 'porsi_pengembalian_lender', 'sektor_usaha',
            'pendidikan', 'jenis_jaminan', 'status_gagal_bayar'
        ]
        
        new_features = [col for col in df.columns if col not in original_features]
        
        self.log(f"\nOriginal Features: {len(original_features)}")
        self.log(f"New Features Created: {len(new_features)}")
        self.log(f"Total Features: {len(df.columns)}")
        
        self.log(f"\nNew Feature Breakdown:")
        self.log(f"  • Date Features: 6 (month, dayofweek, weekofyear, quarter, day, days_since_first)")
        self.log(f"  • Log Transforms: 4 (log_jumlah_pinjaman, log_total_pengembalian, log_porsi_pengembalian_lender, log_durasi_hari)")
        self.log(f"  • Ratio Features: 2 (pengembalian_ratio, lender_ratio)")
        self.log(f"  • Frequency Encoding: 5 (provinsi_freq, jenis_pinjaman_freq, sektor_usaha_freq, pendidikan_freq, jenis_jaminan_freq)")
        self.log(f"  • Duration Bins: 1 (durasi_bins)")
        self.log(f"  • Interactions: 3 (provinsi_sektor_usaha, jenis_pinjaman_sektor_usaha, pendidikan_jenis_jaminan)")
        
        self.log(f"\nDataset Shape:")
        self.log(f"  Rows: {len(df):,}")
        self.log(f"  Columns: {len(df.columns)}")
        self.log(f"  Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        self.log("\n" + "=" * 80)
    
    def get_feature_list(self):
        """Return list of engineered features"""
        return {
            'date_features': ['month', 'dayofweek', 'weekofyear', 'quarter', 'day', 'days_since_first'],
            'log_transforms': ['log_jumlah_pinjaman', 'log_total_pengembalian', 'log_porsi_pengembalian_lender', 'log_durasi_hari'],
            'ratio_features': ['pengembalian_ratio', 'lender_ratio'],
            'frequency_encoding': ['provinsi_freq', 'jenis_pinjaman_freq', 'sektor_usaha_freq', 'pendidikan_freq', 'jenis_jaminan_freq'],
            'duration_bins': ['durasi_bins'],
            'interactions': ['provinsi_sektor_usaha', 'jenis_pinjaman_sektor_usaha', 'pendidikan_jenis_jaminan']
        }


def main():
    """
    Example usage of feature engineering
    """
    print("\n" + "=" * 80)
    print("CREDIT RISK FEATURE ENGINEERING - EXAMPLE")
    print("=" * 80)
    
    # Load training data
    print("\nLoading training data...")
    train_df = pd.read_csv('train.csv')
    print(f"  Loaded: {train_df.shape[0]} rows × {train_df.shape[1]} columns")
    
    # Initialize feature engineer
    fe = CreditRiskFeatureEngineer(verbose=True)
    
    # Apply feature engineering to training data
    print("\nApplying feature engineering to training data...")
    train_fe = fe.engineer_features(train_df, is_train=True)
    
    # Example: Apply to test data (using stored encoders)
    print("\n\nLoading test data...")
    test_df = pd.read_csv('test.csv')
    print(f"  Loaded: {test_df.shape[0]} rows × {test_df.shape[1]} columns")
    
    print("\nApplying feature engineering to test data (using trained encoders)...")
    test_fe = fe.engineer_features(test_df, is_train=False)
    
    # Display sample
    print("\n" + "=" * 80)
    print("SAMPLE ENGINEERED FEATURES (First 5 rows)")
    print("=" * 80)
    
    # Get only new features
    original_cols = [
        'id_transaksi', 'tanggal_pencairan', 'provinsi', 'jenis_pinjaman',
        'status_peminjam', 'jumlah_pinjaman', 'total_pengembalian',
        'durasi_hari', 'porsi_pengembalian_lender', 'sektor_usaha',
        'pendidikan', 'jenis_jaminan', 'status_gagal_bayar'
    ]
    new_cols = [col for col in train_fe.columns if col not in original_cols]
    
    print("\nDate Features:")
    print(train_fe[['tanggal_pencairan', 'month', 'dayofweek', 'quarter', 'days_since_first']].head())
    
    print("\nLog Transform Features:")
    print(train_fe[['jumlah_pinjaman', 'log_jumlah_pinjaman', 'log_total_pengembalian']].head())
    
    print("\nRatio Features:")
    print(train_fe[['pengembalian_ratio', 'lender_ratio']].head())
    
    print("\nFrequency Encoding:")
    print(train_fe[['provinsi', 'provinsi_freq', 'sektor_usaha', 'sektor_usaha_freq']].head())
    
    print("\nDuration Bins:")
    print(train_fe[['durasi_hari', 'durasi_bins']].head())
    
    print("\nInteraction Features:")
    print(train_fe[['provinsi_sektor_usaha', 'jenis_pinjaman_sektor_usaha', 'pendidikan_jenis_jaminan']].head())
    
    # Save engineered datasets
    print("\n" + "=" * 80)
    print("SAVING ENGINEERED DATASETS")
    print("=" * 80)
    
    train_fe.to_csv('train_engineered.csv', index=False)
    test_fe.to_csv('test_engineered.csv', index=False)
    
    print(f"\n✓ Saved: train_engineered.csv ({train_fe.shape[0]} rows × {train_fe.shape[1]} columns)")
    print(f"✓ Saved: test_engineered.csv ({test_fe.shape[0]} rows × {test_fe.shape[1]} columns)")
    
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 80 + "\n")
    
    return train_fe, test_fe, fe


if __name__ == "__main__":
    train_fe, test_fe, fe = main()
