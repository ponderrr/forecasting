"""
M5 Weekly Forecasting Pipeline
Aggregates daily→weekly + advanced feature engineering with selective learning
Implements techniques from November 2025 research papers
"""
import gc
import pickle
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge
import torch
import polars as pl

warnings.filterwarnings('ignore')

# Import models
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available")

# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
WEEKLY_DIR = DATA_DIR / 'weekly'
MODELS_DIR = PROJECT_DIR / 'models' / 'weekly'
OUTPUTS_DIR = PROJECT_DIR / 'outputs' / 'weekly'

# Create directories
WEEKLY_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUTS_DIR / 'visualizations').mkdir(parents=True, exist_ok=True)

# GPU Detection
GPU_AVAILABLE = torch.cuda.is_available()
print(f"CUDA Available: {GPU_AVAILABLE}")
if GPU_AVAILABLE:
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Validation: last 8 weeks
VAL_WEEKS = 8
FORECAST_HORIZON = 8
RANDOM_STATE = 42


# ============================================================
# STEP 1: AGGREGATE DAILY TO WEEKLY
# ============================================================
def aggregate_to_weekly() -> pd.DataFrame:
    """Convert daily sales to weekly aggregates from raw CSV"""
    print("\n" + "=" * 60)
    print("STEP 1: AGGREGATING DAILY TO WEEKLY")
    print("=" * 60)

    # Load daily sales from raw CSV
    print("Loading daily sales from sales_train_validation.csv...")
    sales = pd.read_csv(RAW_DIR / 'sales_train_validation.csv')
    print(f"Loaded sales: {sales.shape}")

    # Load calendar for week mapping (use polars to avoid pyarrow issues)
    calendar_path = PROCESSED_DIR / 'calendar.parquet'
    if calendar_path.exists():
        calendar = pl.read_parquet(calendar_path).to_pandas()
    else:
        calendar = pd.read_csv(RAW_DIR / 'calendar.csv')
    print(f"Loaded calendar: {calendar.shape}")

    # Identify columns
    day_cols = [c for c in sales.columns if c.startswith('d_')]
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']

    # Create day to week mapping
    if 'd' not in calendar.columns:
        # Calendar might have different format - create d column
        calendar['d'] = 'd_' + (calendar.index + 1).astype(str)
    day_to_week = dict(zip(calendar['d'], calendar['wm_yr_wk']))

    print("Melting to long format (this may take a moment)...")
    sales_long = sales.melt(
        id_vars=id_cols,
        value_vars=day_cols,
        var_name='d',
        value_name='sales'
    )
    print(f"Long format shape: {sales_long.shape}")

    # Map days to weeks
    sales_long['wm_yr_wk'] = sales_long['d'].map(day_to_week)
    sales_long = sales_long.dropna(subset=['wm_yr_wk'])
    sales_long['wm_yr_wk'] = sales_long['wm_yr_wk'].astype(int)

    print("Aggregating to weekly...")
    # Mark zero sales for counting
    sales_long['is_zero'] = (sales_long['sales'] == 0).astype(int)
    
    # Aggregate all stats together
    weekly = sales_long.groupby(id_cols + ['wm_yr_wk']).agg(
        weekly_sales=('sales', 'sum'),
        daily_mean=('sales', 'mean'),
        daily_std=('sales', 'std'),
        daily_max=('sales', 'max'),
        zero_days=('is_zero', 'sum')
    ).reset_index()
    weekly['daily_std'] = weekly['daily_std'].fillna(0)
    weekly['zero_ratio'] = weekly['zero_days'] / 7  # Fraction of zero-sales days

    print(f"Weekly data shape: {weekly.shape}")
    print(f"Unique products: {weekly['id'].nunique()}")
    print(f"Weeks per product: {weekly.groupby('id').size().mean():.1f}")

    # Sample products for faster processing (use sampled_products if available)
    sampled_path = PROCESSED_DIR / 'sampled_products.parquet'
    if sampled_path.exists():
        # Use polars to read parquet (avoids pyarrow conversion issues)
        sampled = pl.read_parquet(sampled_path).to_pandas()
        sampled_ids = sampled['id'].unique()
        weekly_sampled = weekly[weekly['id'].isin(sampled_ids)].copy()
        print(f"Using sampled products: {weekly_sampled['id'].nunique()} products")
    else:
        # Sample randomly if no sampled file exists
        unique_ids = weekly['id'].unique()
        n_sample = min(500, len(unique_ids))
        np.random.seed(RANDOM_STATE)
        sampled_ids = np.random.choice(unique_ids, n_sample, replace=False)
        weekly_sampled = weekly[weekly['id'].isin(sampled_ids)].copy()
        print(f"Randomly sampled: {n_sample} products")

    # Save
    weekly_sampled.to_parquet(WEEKLY_DIR / 'weekly_sampled.parquet', index=False)
    print(f"Saved: {WEEKLY_DIR / 'weekly_sampled.parquet'}")

    # Memory cleanup
    del sales, sales_long, weekly
    gc.collect()

    return weekly_sampled


# ============================================================
# STEP 2: ADVANCED FEATURE ENGINEERING
# ============================================================
def create_advanced_features(weekly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features with insights from November 2025 research:
    - Standard lag/rolling features
    - Noise structure features (Structured Noise Modeling)
    - Concept drift features (Drift Mitigation)
    - Selective learning weights (Selective Learning)
    """
    print("\n" + "=" * 60)
    print("STEP 2: ADVANCED FEATURE ENGINEERING")
    print("=" * 60)

    features_list = []
    products = weekly_df['id'].unique()

    for product_id in tqdm(products, desc="Engineering features"):
        df = weekly_df[weekly_df['id'] == product_id].sort_values('wm_yr_wk').copy()

        if len(df) < 30:
            continue

        # === STANDARD LAG FEATURES ===
        for lag in [1, 2, 3, 4, 8, 12, 26, 52]:
            df[f'lag_{lag}w'] = df['weekly_sales'].shift(lag)

        # === ROLLING STATISTICS ===
        for window in [4, 8, 13, 26, 52]:
            roll = df['weekly_sales'].rolling(window, min_periods=1)
            df[f'roll_mean_{window}w'] = roll.mean()
            df[f'roll_std_{window}w'] = roll.std().fillna(0)
            df[f'roll_min_{window}w'] = roll.min()
            df[f'roll_max_{window}w'] = roll.max()

        # === SAME WEEK LAST YEAR ===
        df['same_week_ly'] = df['weekly_sales'].shift(52)
        df['same_week_ly_diff'] = df['weekly_sales'] - df['same_week_ly']
        df['same_week_ly_ratio'] = df['weekly_sales'] / (df['same_week_ly'] + 0.1)

        # === TREND FEATURES ===
        df['week_num'] = range(len(df))
        df['expanding_mean'] = df['weekly_sales'].expanding(min_periods=4).mean()
        df['trend_ratio'] = df['weekly_sales'] / (df['expanding_mean'] + 0.1)

        # === SEASONALITY FEATURES ===
        df['week_of_year'] = df['wm_yr_wk'] % 100
        df['year'] = df['wm_yr_wk'] // 100
        df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)

        # === NOISE STRUCTURE FEATURES (Structured Noise Modeling paper) ===
        # Capture the structure of volatility/noise
        roll_mean_4 = df['weekly_sales'].rolling(4).mean()
        roll_mean_13 = df['weekly_sales'].rolling(13).mean()
        df['volatility_4w'] = df['weekly_sales'].rolling(4).std() / (roll_mean_4 + 0.1)
        df['volatility_13w'] = df['weekly_sales'].rolling(13).std() / (roll_mean_13 + 0.1)
        df['zero_freq_4w'] = df['zero_ratio'].rolling(4).mean()  # How often zero days occur
        df['zero_freq_13w'] = df['zero_ratio'].rolling(13).mean()
        df['noise_stability'] = df['volatility_4w'] / (df['volatility_13w'] + 0.01)  # Is noise consistent?
        df['cv_4w'] = df['roll_std_4w'] / (df['roll_mean_4w'] + 0.1)  # Coefficient of variation

        # === CONCEPT DRIFT FEATURES (Concept Drift Mitigation paper) ===
        # Detect when patterns are changing
        df['mean_shift_4w'] = df['roll_mean_4w'] - df['roll_mean_13w']  # Short vs medium term
        df['mean_shift_13w'] = df['roll_mean_13w'] - df['roll_mean_52w']  # Medium vs long term
        df['std_shift'] = df['roll_std_4w'] - df['roll_std_13w']
        df['drift_magnitude'] = np.sqrt(df['mean_shift_4w'] ** 2 + df['std_shift'] ** 2)
        df['recent_vs_history'] = df['roll_mean_4w'] / (df['roll_mean_52w'] + 0.1)

        # === SELECTIVE LEARNING WEIGHTS (Selective Learning paper) ===
        # Downweight noisy/anomalous observations
        rolling_mean = df['roll_mean_13w'].fillna(df['weekly_sales'].mean())
        rolling_std = df['roll_std_13w'].fillna(df['weekly_sales'].std())

        # Z-score for anomaly detection
        z_score = np.abs((df['weekly_sales'] - rolling_mean) / (rolling_std + 0.1))

        # Sample weight: downweight anomalies and zero-heavy weeks
        df['sample_weight'] = 1.0 / (1.0 + z_score * 0.5)  # Anomaly penalty
        df['sample_weight'] *= (1.0 - df['zero_ratio'] * 0.3)  # Zero days penalty
        df['sample_weight'] = df['sample_weight'].clip(0.2, 1.0)  # Keep minimum weight

        # === INTERACTION FEATURES ===
        df['lag1_x_trend'] = df['lag_1w'] * df['trend_ratio']
        df['seasonality_x_lag'] = df['week_sin'] * df['lag_1w']
        df['volatility_x_drift'] = df['volatility_4w'] * df['drift_magnitude']

        # === MOMENTUM FEATURES ===
        df['momentum_1w'] = df['weekly_sales'] - df['lag_1w']
        df['momentum_4w'] = df['weekly_sales'] - df['lag_4w']
        df['acceleration'] = df['momentum_1w'] - df['momentum_1w'].shift(1)

        # Fill NaN values
        df = df.fillna(0)
        features_list.append(df)

    features_df = pd.concat(features_list, ignore_index=True)
    features_df.to_parquet(WEEKLY_DIR / 'weekly_features.parquet', index=False)

    # Count feature columns
    exclude_cols = {'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 
                    'wm_yr_wk', 'weekly_sales', 'sample_weight'}
    feature_cols = [c for c in features_df.columns if c not in exclude_cols]

    print(f"Features created: {features_df.shape}")
    print(f"Feature columns: {len(feature_cols)}")
    print(f"Products with features: {features_df['id'].nunique()}")

    return features_df


# ============================================================
# STEP 3: TRAIN MODELS WITH SELECTIVE LEARNING
# ============================================================
def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate directional accuracy (predicting up/down movements)"""
    if len(y_true) < 2:
        return 50.0
    true_dir = np.diff(np.array(y_true)) > 0
    pred_dir = np.diff(np.array(y_pred)) > 0
    return np.mean(true_dir == pred_dir) * 100


def train_weekly_models(features_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Train models with:
    - Sample weights from selective learning
    - GPU acceleration (tree_method='gpu_hist', task_type='GPU')
    - Early stopping
    """
    print("\n" + "=" * 60)
    print("STEP 3: TRAINING WEEKLY MODELS")
    print("=" * 60)

    # Define columns to exclude from features
    exclude_cols = {'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
                    'wm_yr_wk', 'weekly_sales', 'sample_weight', 'zero_days', 'zero_ratio',
                    'daily_mean', 'daily_std', 'daily_max'}

    feature_cols = [c for c in features_df.columns if c not in exclude_cols
                    and features_df[c].dtype in ['int16', 'int32', 'int64', 'float32', 'float64']]

    print(f"Using {len(feature_cols)} features")
    print(f"GPU Training: {GPU_AVAILABLE}")

    # Model configurations with GPU support
    lgb_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'n_estimators': 1000,
        'learning_rate': 0.03,
        'num_leaves': 63,
        'max_depth': 8,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'lambda_l1': 0.1,
        'lambda_l2': 0.1,
        'verbose': -1,
        'n_jobs': -1,
        'random_state': RANDOM_STATE,
    }

    xgb_params = {
        'objective': 'reg:squarederror',
        'n_estimators': 1000,
        'learning_rate': 0.03,
        'max_depth': 8,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'tree_method': 'hist',  # Use hist with device=cuda for GPU
        'device': 'cuda' if GPU_AVAILABLE else 'cpu',
        'verbosity': 0,
        'random_state': RANDOM_STATE,
    }

    cb_params = {
        'iterations': 1000,
        'learning_rate': 0.03,
        'depth': 8,
        'l2_leaf_reg': 3,
        'task_type': 'GPU' if GPU_AVAILABLE else 'CPU',  # GPU ACCELERATION
        'devices': '0',
        'verbose': False,
        'random_seed': RANDOM_STATE,
    }

    all_results = []
    all_val_preds = []
    products = features_df['id'].unique()

    for product_id in tqdm(products, desc="Training models"):
        df = features_df[features_df['id'] == product_id].sort_values('wm_yr_wk')

        if len(df) < 30:
            continue

        # Train/validation split (last VAL_WEEKS for validation)
        train = df.iloc[:-VAL_WEEKS]
        val = df.iloc[-VAL_WEEKS:]

        if len(train) < 20 or len(val) < VAL_WEEKS:
            continue

        X_train = train[feature_cols].fillna(0)
        y_train = train['weekly_sales']
        w_train = train['sample_weight'].values  # SELECTIVE LEARNING WEIGHTS

        X_val = val[feature_cols].fillna(0)
        y_val = val['weekly_sales'].values

        preds = {}
        models = {}

        # LightGBM with sample weights
        if LIGHTGBM_AVAILABLE:
            try:
                model = lgb.LGBMRegressor(**lgb_params)
                model.fit(
                    X_train, y_train,
                    sample_weight=w_train,  # SELECTIVE LEARNING
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(50, verbose=False)]
                )
                preds['lightgbm'] = np.maximum(model.predict(X_val), 0)
                models['lightgbm'] = model
            except Exception as e:
                print(f"LightGBM error for {product_id}: {e}")

        # XGBoost with sample weights and GPU
        if XGBOOST_AVAILABLE:
            try:
                model = xgb.XGBRegressor(**xgb_params)
                model.fit(
                    X_train, y_train,
                    sample_weight=w_train,  # SELECTIVE LEARNING
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
                preds['xgboost'] = np.maximum(model.predict(X_val), 0)
                models['xgboost'] = model
            except Exception as e:
                print(f"XGBoost error for {product_id}: {e}")

        # CatBoost with sample weights and GPU
        if CATBOOST_AVAILABLE:
            try:
                model = CatBoostRegressor(**cb_params)
                model.fit(
                    X_train, y_train,
                    sample_weight=w_train,  # SELECTIVE LEARNING
                    eval_set=(X_val, y_val),
                    early_stopping_rounds=50,
                    verbose=False
                )
                preds['catboost'] = np.maximum(model.predict(X_val), 0)
                models['catboost'] = model
            except Exception as e:
                print(f"CatBoost error for {product_id}: {e}")

        if len(preds) < 2:
            continue

        # Save models for this product
        product_dir = MODELS_DIR / product_id.replace('_', '-')
        product_dir.mkdir(exist_ok=True)
        for name, m in models.items():
            with open(product_dir / f'{name}.pkl', 'wb') as f:
                pickle.dump(m, f)

        # Simple ensemble (average predictions)
        ensemble_pred = np.mean(list(preds.values()), axis=0)

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_val, ensemble_pred))
        mae = mean_absolute_error(y_val, ensemble_pred)
        dir_acc = directional_accuracy(y_val, ensemble_pred)

        all_results.append({
            'product_id': product_id,
            'rmse': rmse,
            'mae': mae,
            'dir_accuracy': dir_acc,
            'n_models': len(preds),
            'mean_weekly_sales': y_val.mean(),
            'std_weekly_sales': y_val.std()
        })

        # Store validation predictions for meta-learner
        val_pred_df = pd.DataFrame({
            'product_id': product_id,
            'wm_yr_wk': val['wm_yr_wk'].values,
            'actual': y_val,
            **{f'pred_{k}': v for k, v in preds.items()}
        })
        all_val_preds.append(val_pred_df)

    # Save feature columns for forecasting
    with open(MODELS_DIR / 'feature_cols.pkl', 'wb') as f:
        pickle.dump(feature_cols, f)

    results_df = pd.DataFrame(all_results)
    val_preds_df = pd.concat(all_val_preds, ignore_index=True) if all_val_preds else pd.DataFrame()

    results_df.to_csv(OUTPUTS_DIR / 'base_model_results.csv', index=False)
    if len(val_preds_df) > 0:
        val_preds_df.to_parquet(MODELS_DIR / 'all_val_predictions.parquet', index=False)

    print(f"\n{'=' * 40}")
    print("BASE MODEL RESULTS (Before Meta-Learner)")
    print(f"{'=' * 40}")
    print(f"Products trained: {len(results_df)}")
    print(f"Mean RMSE: {results_df['rmse'].mean():.4f}")
    print(f"Mean MAE: {results_df['mae'].mean():.4f}")
    print(f"Mean Dir Accuracy: {results_df['dir_accuracy'].mean():.2f}%")
    print(f"Median Dir Accuracy: {results_df['dir_accuracy'].median():.2f}%")
    print(f"Products > 70% Dir Acc: {(results_df['dir_accuracy'] > 70).sum()}")
    print(f"Products > 80% Dir Acc: {(results_df['dir_accuracy'] > 80).sum()}")

    return results_df, val_preds_df


# ============================================================
# STEP 4: MULTI-LAYER STACKING ENSEMBLE (RIDGE META-LEARNER)
# ============================================================
def train_meta_learner(val_preds_df: pd.DataFrame) -> Tuple[pd.DataFrame, Ridge]:
    """
    Multi-layer stacking from November 2025 paper:
    - Layer 1: Base model predictions
    - Layer 2: Ridge meta-learner with context features
    """
    print("\n" + "=" * 60)
    print("STEP 4: RIDGE META-LEARNER ENSEMBLE")
    print("=" * 60)

    if len(val_preds_df) == 0:
        print("No validation predictions available!")
        return pd.DataFrame(), None

    # Prepare meta-features
    pred_cols = [c for c in val_preds_df.columns if c.startswith('pred_')]
    print(f"Base models: {pred_cols}")

    X_meta = val_preds_df[pred_cols].values
    y_meta = val_preds_df['actual'].values

    # Add context features (model disagreement as confidence indicator)
    pred_std = np.std(X_meta, axis=1, keepdims=True)
    pred_mean = np.mean(X_meta, axis=1, keepdims=True)
    pred_max = np.max(X_meta, axis=1, keepdims=True)
    pred_min = np.min(X_meta, axis=1, keepdims=True)

    X_meta_enhanced = np.hstack([X_meta, pred_std, pred_mean, pred_max, pred_min])

    # Train global Ridge meta-learner
    meta_learner = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    meta_learner.fit(X_meta_enhanced, y_meta)

    # Save meta-learner
    with open(MODELS_DIR / 'meta_learner.pkl', 'wb') as f:
        pickle.dump(meta_learner, f)

    # Evaluate on training data
    meta_preds = meta_learner.predict(X_meta_enhanced)
    meta_preds = np.maximum(meta_preds, 0)

    # Group by product for proper evaluation
    val_preds_df['meta_pred'] = meta_preds

    final_results = []
    for product_id in val_preds_df['product_id'].unique():
        pdf = val_preds_df[val_preds_df['product_id'] == product_id].sort_values('wm_yr_wk')
        y_true = pdf['actual'].values
        y_pred = pdf['meta_pred'].values

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        dir_acc = directional_accuracy(y_true, y_pred)

        final_results.append({
            'product_id': product_id,
            'rmse': rmse,
            'mae': mae,
            'dir_accuracy': dir_acc,
            'mean_weekly_sales': y_true.mean()
        })

    final_df = pd.DataFrame(final_results)
    final_df.to_csv(OUTPUTS_DIR / 'final_results.csv', index=False)

    print(f"\n{'=' * 40}")
    print("FINAL RESULTS (After Meta-Learner)")
    print(f"{'=' * 40}")
    print(f"Mean RMSE: {final_df['rmse'].mean():.4f}")
    print(f"Mean MAE: {final_df['mae'].mean():.4f}")
    print(f"Mean Dir Accuracy: {final_df['dir_accuracy'].mean():.2f}%")
    print(f"Median Dir Accuracy: {final_df['dir_accuracy'].median():.2f}%")
    print(f"Products > 70% Dir Acc: {(final_df['dir_accuracy'] > 70).sum()}")
    print(f"Products > 80% Dir Acc: {(final_df['dir_accuracy'] > 80).sum()}")
    print(f"Products > 90% Dir Acc: {(final_df['dir_accuracy'] > 90).sum()}")

    # Print meta-learner weights
    base_models = [c.replace('pred_', '') for c in pred_cols]
    print(f"\nMeta-learner coefficients:")
    for i, model in enumerate(base_models):
        if i < len(meta_learner.coef_):
            print(f"  {model}: {meta_learner.coef_[i]:.4f}")
    print(f"  pred_std: {meta_learner.coef_[len(base_models)]:.4f}")
    print(f"  pred_mean: {meta_learner.coef_[len(base_models)+1]:.4f}")
    print(f"  intercept: {meta_learner.intercept_:.4f}")

    return final_df, meta_learner


# ============================================================
# STEP 5: GENERATE 8-WEEK FORECASTS WITH INTERVALS
# ============================================================
def generate_weekly_forecasts(features_df: pd.DataFrame) -> pd.DataFrame:
    """Generate 8-week forward forecasts with prediction intervals"""
    print("\n" + "=" * 60)
    print("STEP 5: GENERATING 8-WEEK FORECASTS")
    print("=" * 60)

    # Load feature columns and meta-learner
    with open(MODELS_DIR / 'feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)

    meta_learner_path = MODELS_DIR / 'meta_learner.pkl'
    if meta_learner_path.exists():
        with open(meta_learner_path, 'rb') as f:
            meta_learner = pickle.load(f)
    else:
        meta_learner = None
        print("Warning: No meta-learner found, using simple average")

    all_forecasts = []
    products = features_df['id'].unique()

    for product_id in tqdm(products, desc="Forecasting"):
        product_dir = MODELS_DIR / product_id.replace('_', '-')
        if not product_dir.exists():
            continue

        # Load models
        models = {}
        for model_name in ['lightgbm', 'xgboost', 'catboost']:
            model_path = product_dir / f'{model_name}.pkl'
            if model_path.exists():
                with open(model_path, 'rb') as f:
                    models[model_name] = pickle.load(f)

        if len(models) < 2:
            continue

        # Get historical data for this product
        df = features_df[features_df['id'] == product_id].sort_values('wm_yr_wk')
        last_week = df['wm_yr_wk'].max()

        # Recursive forecasting: use previous forecasts as inputs
        history = df['weekly_sales'].tolist()
        forecasts = []

        for h in range(FORECAST_HORIZON):
            # Create features for this forecast step
            feat_row = {}
            all_values = history + forecasts

            # Lag features
            for lag in [1, 2, 3, 4, 8, 12, 26, 52]:
                if len(all_values) >= lag:
                    feat_row[f'lag_{lag}w'] = all_values[-lag]
                else:
                    feat_row[f'lag_{lag}w'] = 0

            # Rolling statistics
            for window in [4, 8, 13, 26, 52]:
                if len(all_values) >= window:
                    window_data = all_values[-window:]
                    feat_row[f'roll_mean_{window}w'] = np.mean(window_data)
                    feat_row[f'roll_std_{window}w'] = np.std(window_data)
                    feat_row[f'roll_min_{window}w'] = np.min(window_data)
                    feat_row[f'roll_max_{window}w'] = np.max(window_data)
                else:
                    feat_row[f'roll_mean_{window}w'] = np.mean(all_values) if all_values else 0
                    feat_row[f'roll_std_{window}w'] = np.std(all_values) if len(all_values) > 1 else 0
                    feat_row[f'roll_min_{window}w'] = np.min(all_values) if all_values else 0
                    feat_row[f'roll_max_{window}w'] = np.max(all_values) if all_values else 0

            # Fill remaining features with last known values
            for col in feature_cols:
                if col not in feat_row:
                    if col in df.columns:
                        feat_row[col] = df[col].iloc[-1]
                    else:
                        feat_row[col] = 0

            # Make predictions from all base models
            X = pd.DataFrame([feat_row])[feature_cols].fillna(0)

            preds = {}
            for name, model in models.items():
                preds[name] = max(0, model.predict(X)[0])

            # Apply meta-learner if available
            if meta_learner is not None:
                pred_array = np.array([[
                    preds.get('lightgbm', 0),
                    preds.get('xgboost', 0),
                    preds.get('catboost', 0)
                ]])
                pred_std = np.std(pred_array)
                pred_mean = np.mean(pred_array)
                pred_max = np.max(pred_array)
                pred_min = np.min(pred_array)

                X_meta = np.array([[
                    preds.get('lightgbm', 0),
                    preds.get('xgboost', 0),
                    preds.get('catboost', 0),
                    pred_std, pred_mean, pred_max, pred_min
                ]])

                final_pred = max(0, meta_learner.predict(X_meta)[0])
            else:
                final_pred = np.mean(list(preds.values()))

            forecasts.append(final_pred)

            # Calculate prediction interval using model disagreement
            model_preds = list(preds.values())
            pred_std_val = np.std(model_preds) if len(model_preds) > 1 else final_pred * 0.2

            all_forecasts.append({
                'product_id': product_id,
                'forecast_week': h + 1,
                'wm_yr_wk': last_week + h + 1,
                'point_forecast': final_pred,
                'pred_lightgbm': preds.get('lightgbm', np.nan),
                'pred_xgboost': preds.get('xgboost', np.nan),
                'pred_catboost': preds.get('catboost', np.nan),
                'model_std': pred_std_val
            })

    forecasts_df = pd.DataFrame(all_forecasts)

    if len(forecasts_df) > 0:
        # Add prediction intervals (using model disagreement + horizon uncertainty)
        # Uncertainty grows with forecast horizon
        horizon_factor = 1 + (forecasts_df['forecast_week'] - 1) * 0.1
        forecasts_df['interval_width'] = forecasts_df['model_std'] * horizon_factor

        forecasts_df['lower_80'] = np.maximum(0, forecasts_df['point_forecast'] - 1.28 * forecasts_df['interval_width'])
        forecasts_df['upper_80'] = forecasts_df['point_forecast'] + 1.28 * forecasts_df['interval_width']
        forecasts_df['lower_95'] = np.maximum(0, forecasts_df['point_forecast'] - 1.96 * forecasts_df['interval_width'])
        forecasts_df['upper_95'] = forecasts_df['point_forecast'] + 1.96 * forecasts_df['interval_width']

        # Save forecasts
        forecasts_df.to_parquet(OUTPUTS_DIR / 'weekly_forecasts.parquet', index=False)
        forecasts_df.to_csv(OUTPUTS_DIR / 'weekly_forecasts.csv', index=False)

    print(f"\nForecasts generated: {len(forecasts_df)} rows")
    print(f"Products forecasted: {forecasts_df['product_id'].nunique() if len(forecasts_df) > 0 else 0}")
    print(f"Forecast horizon: {FORECAST_HORIZON} weeks")
    print(f"Saved to: {OUTPUTS_DIR}")

    return forecasts_df


# ============================================================
# STEP 6: CREATE VISUALIZATIONS FOR POWERPOINT
# ============================================================
def create_visualizations(results_df: pd.DataFrame, forecasts_df: pd.DataFrame) -> None:
    """Create publication-quality charts for PowerPoint"""
    print("\n" + "=" * 60)
    print("STEP 6: CREATING VISUALIZATIONS")
    print("=" * 60)

    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12

    viz_dir = OUTPUTS_DIR / 'visualizations'
    viz_dir.mkdir(exist_ok=True)

    # Color palette
    colors = {
        'primary': '#2E86AB',
        'secondary': '#A23B72',
        'success': '#28A745',
        'warning': '#FFC107',
        'danger': '#DC3545',
        'info': '#17A2B8'
    }

    # 1. Directional Accuracy Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(results_df['dir_accuracy'], bins=25, 
                                color=colors['primary'], edgecolor='white', alpha=0.8)
    
    # Color bars by threshold
    for i, (patch, left_edge) in enumerate(zip(patches, bins[:-1])):
        if left_edge >= 80:
            patch.set_facecolor(colors['success'])
        elif left_edge >= 70:
            patch.set_facecolor(colors['warning'])
    
    ax.axvline(results_df['dir_accuracy'].mean(), color=colors['danger'], linestyle='--', linewidth=2,
               label=f'Mean: {results_df["dir_accuracy"].mean():.1f}%')
    ax.axvline(70, color=colors['warning'], linestyle=':', linewidth=2, alpha=0.7, label='70% threshold')
    ax.axvline(80, color=colors['success'], linestyle=':', linewidth=2, alpha=0.7, label='80% threshold')
    
    ax.set_xlabel('Directional Accuracy (%)')
    ax.set_ylabel('Number of Products')
    ax.set_title('Weekly Forecasting: Directional Accuracy Distribution', fontweight='bold')
    ax.legend(loc='upper left')
    ax.set_xlim(0, 100)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'dir_accuracy_distribution.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    # 2. RMSE vs Directional Accuracy Scatter
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if 'mean_weekly_sales' in results_df.columns:
        scatter = ax.scatter(results_df['rmse'], results_df['dir_accuracy'],
                            c=results_df['mean_weekly_sales'], cmap='viridis',
                            alpha=0.6, s=50, edgecolor='white', linewidth=0.5)
        plt.colorbar(scatter, label='Mean Weekly Sales', ax=ax)
    else:
        ax.scatter(results_df['rmse'], results_df['dir_accuracy'],
                  c=colors['primary'], alpha=0.6, s=50, edgecolor='white', linewidth=0.5)
    
    ax.axhline(70, color=colors['warning'], linestyle=':', alpha=0.5, label='70% threshold')
    ax.axhline(80, color=colors['success'], linestyle=':', alpha=0.5, label='80% threshold')
    
    ax.set_xlabel('RMSE')
    ax.set_ylabel('Directional Accuracy (%)')
    ax.set_title('RMSE vs Directional Accuracy by Product', fontweight='bold')
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'rmse_vs_accuracy.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    # 3. Sample Forecast Plots with Intervals
    if len(forecasts_df) > 0 and len(results_df) >= 3:
        # Select top 3 products by directional accuracy
        top_products = results_df.nlargest(3, 'dir_accuracy')['product_id'].values

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for ax, pid in zip(axes, top_products[:3]):
            pf = forecasts_df[forecasts_df['product_id'] == pid]
            if len(pf) > 0:
                ax.plot(pf['forecast_week'], pf['point_forecast'], 'o-', 
                       color=colors['primary'], linewidth=2, markersize=8, label='Forecast')
                ax.fill_between(pf['forecast_week'], pf['lower_80'], pf['upper_80'],
                               alpha=0.3, color=colors['primary'], label='80% CI')
                ax.fill_between(pf['forecast_week'], pf['lower_95'], pf['upper_95'],
                               alpha=0.15, color=colors['primary'], label='95% CI')
                ax.set_xlabel('Weeks Ahead')
                ax.set_ylabel('Weekly Sales')
                
                # Truncate long product IDs
                short_pid = pid[:25] + '...' if len(pid) > 25 else pid
                ax.set_title(short_pid, fontsize=10)
                ax.legend(fontsize=8)
                ax.set_xticks(range(1, FORECAST_HORIZON + 1))
        
        plt.suptitle('Sample 8-Week Forecasts with Prediction Intervals', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(viz_dir / 'sample_forecasts.png', dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

    # 4. Model Comparison Bar Chart
    if 'pred_lightgbm' in forecasts_df.columns:
        # Load base model results for comparison
        base_results = pd.read_csv(OUTPUTS_DIR / 'base_model_results.csv')
        final_results = results_df
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = ['Before Meta-Learner', 'After Meta-Learner']
        means = [base_results['dir_accuracy'].mean(), final_results['dir_accuracy'].mean()]
        medians = [base_results['dir_accuracy'].median(), final_results['dir_accuracy'].median()]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, means, width, label='Mean', color=colors['primary'])
        bars2 = ax.bar(x + width/2, medians, width, label='Median', color=colors['secondary'])
        
        ax.axhline(70, color=colors['warning'], linestyle='--', alpha=0.7, label='70% target')
        ax.axhline(80, color=colors['success'], linestyle='--', alpha=0.7, label='80% target')
        
        ax.set_ylabel('Directional Accuracy (%)')
        ax.set_title('Meta-Learner Impact on Directional Accuracy', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim(0, 100)
        
        # Add value labels
        for bar in bars1 + bars2:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'meta_learner_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

    # 5. Summary Statistics Card
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')

    pct_above_70 = (results_df['dir_accuracy'] > 70).mean() * 100
    pct_above_80 = (results_df['dir_accuracy'] > 80).mean() * 100

    summary_text = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║              WEEKLY FORECASTING RESULTS                       ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Products Analyzed: {len(results_df):>6}                                   ║
    ║  Forecast Horizon:  8 weeks                                  ║
    ║                                                              ║
    ║  DIRECTIONAL ACCURACY                                        ║
    ║  ─────────────────────────────                               ║
    ║    • Mean:     {results_df['dir_accuracy'].mean():>6.1f}%                                    ║
    ║    • Median:   {results_df['dir_accuracy'].median():>6.1f}%                                    ║
    ║    • Std Dev:  {results_df['dir_accuracy'].std():>6.1f}%                                    ║
    ║                                                              ║
    ║    Products > 70%: {(results_df['dir_accuracy'] > 70).sum():>4} ({pct_above_70:>5.1f}%)                      ║
    ║    Products > 80%: {(results_df['dir_accuracy'] > 80).sum():>4} ({pct_above_80:>5.1f}%)                      ║
    ║                                                              ║
    ║  RMSE                                                        ║
    ║  ─────────────────────────────                               ║
    ║    • Mean:     {results_df['rmse'].mean():>8.2f}                                  ║
    ║    • Median:   {results_df['rmse'].median():>8.2f}                                  ║
    ║                                                              ║
    ║  TECHNIQUES APPLIED                                          ║
    ║  ─────────────────────────────                               ║
    ║    ✓ Selective Learning (sample weights)                     ║
    ║    ✓ Structured Noise Features                               ║
    ║    ✓ Concept Drift Detection                                 ║
    ║    ✓ Ridge Meta-Learner Ensemble                             ║
    ║    ✓ GPU Acceleration                                        ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """

    ax.text(0.05, 0.5, summary_text, fontsize=11, family='monospace',
            verticalalignment='center', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='#333333', linewidth=2))

    plt.tight_layout()
    plt.savefig(viz_dir / 'summary_card.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    # 6. Accuracy by Sales Volume Tier
    if 'mean_weekly_sales' in results_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create volume tiers
        results_df_copy = results_df.copy()
        results_df_copy['volume_tier'] = pd.qcut(results_df_copy['mean_weekly_sales'], 
                                                  q=3, labels=['Low', 'Medium', 'High'])
        
        tier_stats = results_df_copy.groupby('volume_tier')['dir_accuracy'].agg(['mean', 'std', 'count'])
        
        x = np.arange(len(tier_stats))
        bars = ax.bar(x, tier_stats['mean'], yerr=tier_stats['std'], 
                     color=[colors['info'], colors['warning'], colors['success']],
                     edgecolor='white', linewidth=2, capsize=5)
        
        ax.axhline(70, color=colors['warning'], linestyle='--', alpha=0.7)
        ax.axhline(80, color=colors['success'], linestyle='--', alpha=0.7)
        
        ax.set_ylabel('Directional Accuracy (%)')
        ax.set_xlabel('Sales Volume Tier')
        ax.set_title('Directional Accuracy by Sales Volume Tier', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tier_stats.index)
        ax.set_ylim(0, 100)
        
        # Add count labels
        for bar, count in zip(bars, tier_stats['count']):
            ax.annotate(f'n={count}',
                       xy=(bar.get_x() + bar.get_width() / 2, 5),
                       ha='center', va='bottom', fontsize=10, color='white', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'accuracy_by_volume.png', dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

    print(f"\nVisualizations saved to: {viz_dir}")
    print("  - dir_accuracy_distribution.png")
    print("  - rmse_vs_accuracy.png")
    print("  - sample_forecasts.png")
    print("  - meta_learner_comparison.png")
    print("  - summary_card.png")
    print("  - accuracy_by_volume.png")


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    """Run complete weekly forecasting pipeline"""
    start_time = datetime.now()
    
    print("=" * 60)
    print("M5 WEEKLY FORECASTING PIPELINE")
    print(f"Started: {start_time}")
    print("=" * 60)
    print("\nImplementing techniques from November 2025 research:")
    print("  • Selective Learning (downweight noisy samples)")
    print("  • Structured Noise Features (volatility, zero-frequency)")
    print("  • Concept Drift Features (trend shifts)")
    print("  • Multi-layer Stacking Ensemble (Ridge meta-learner)")
    print("  • GPU Acceleration (device='cuda', task_type='GPU')")
    print("=" * 60)

    try:
        # Step 1: Aggregate daily to weekly
        weekly_df = aggregate_to_weekly()
        gc.collect()

        # Step 2: Feature engineering
        features_df = create_advanced_features(weekly_df)
        gc.collect()

        # Step 3: Train base models with selective learning
        base_results, val_preds = train_weekly_models(features_df)
        gc.collect()

        # Step 4: Train Ridge meta-learner
        final_results, meta_learner = train_meta_learner(val_preds)
        gc.collect()

        # Step 5: Generate 8-week forecasts
        forecasts = generate_weekly_forecasts(features_df)
        gc.collect()

        # Step 6: Create visualizations for PowerPoint
        create_visualizations(final_results, forecasts)

        # Final summary
        end_time = datetime.now()
        duration = end_time - start_time

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE!")
        print("=" * 60)
        print(f"\nRuntime: {duration}")
        print(f"\nFinal Results:")
        print(f"  Mean Directional Accuracy: {final_results['dir_accuracy'].mean():.2f}%")
        print(f"  Median Directional Accuracy: {final_results['dir_accuracy'].median():.2f}%")
        print(f"  Products > 70% Accuracy: {(final_results['dir_accuracy'] > 70).sum()}")
        print(f"  Products > 80% Accuracy: {(final_results['dir_accuracy'] > 80).sum()}")
        print(f"\nOutputs saved to: {OUTPUTS_DIR}")
        print(f"  - final_results.csv")
        print(f"  - weekly_forecasts.csv")
        print(f"  - weekly_forecasts.parquet")
        print(f"  - visualizations/")
        print("=" * 60)

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

