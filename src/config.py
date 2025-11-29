"""
M5 Forecasting System Configuration
Hardware detection, paths, and hyperparameters
"""

import os
import torch
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
MIDDLE_OUT_DIR = MODELS_DIR / "middle_out"
SAMPLED_DIR = MODELS_DIR / "sampled"
ENSEMBLE_DIR = MODELS_DIR / "ensemble"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Create directories
for dir_path in [PROCESSED_DATA_DIR, FEATURES_DIR, MIDDLE_OUT_DIR, SAMPLED_DIR,
                 ENSEMBLE_DIR, METRICS_DIR, VISUALIZATIONS_DIR, CHECKPOINTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# HARDWARE CONFIGURATION
# =============================================================================

# GPU Detection
CUDA_AVAILABLE = torch.cuda.is_available()
GPU_DEVICE_COUNT = torch.cuda.device_count() if CUDA_AVAILABLE else 0

print(f"CUDA Available: {CUDA_AVAILABLE}")
if CUDA_AVAILABLE:
    print(f"GPU Device Count: {GPU_DEVICE_COUNT}")
    for i in range(GPU_DEVICE_COUNT):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("Using CPU for all computations")

# Memory limits (conservative for 16GB RAM)
MAX_RAM_USAGE_GB = 12
CHUNK_SIZE_PRODUCTS = 100  # Process products in batches

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# Time periods
TRAIN_END_DAY = 1885  # End of training period (d_1 to d_1885)
VAL_START_DAY = 1886   # Start of validation period (d_1886 to d_1913)
TEST_START_DAY = 1914  # Start of test period (d_1914 to d_1941)

# Sampling configuration
N_SAMPLED_PRODUCTS = 500  # Sample 500 products total
PRODUCTS_PER_STORE = 50   # 50 products per store
N_STORES = 10             # 10 stores

# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

# Lag features
LAG_FEATURES = [1, 2, 3, 7, 14, 21, 28]

# Rolling window features
ROLLING_WINDOWS = [7, 14, 28]
ROLLING_STATS = ['mean', 'std', 'min', 'max']

# Calendar features
CALENDAR_FEATURES = [
    'weekday', 'month', 'quarter', 'year',
    'is_weekend', 'is_holiday', 'days_to_holiday', 'days_after_holiday',
    'is_snap_day'  # SNAP purchase days
]

# Price features
PRICE_FEATURES = [
    'price', 'price_momentum_7', 'price_momentum_14', 'price_momentum_28',
    'price_rolling_mean_7', 'price_rolling_std_7'
]

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Common model parameters
EARLY_STOPPING_ROUNDS = 50
RANDOM_STATE = 42

# LightGBM parameters - OPTIMIZED via Optuna (2025-11-29)
LIGHTGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 166,
    'learning_rate': 0.1066,
    'feature_fraction': 0.5983,
    'bagging_fraction': 0.4504,
    'bagging_freq': 1,
    'max_depth': 3,
    'min_child_samples': 31,
    'min_split_gain': 0.9095,
    'n_estimators': 660,
    'lambda_l1': 3.4e-07,
    'lambda_l2': 8.26e-07,
    'verbose': -1,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'device': 'cpu',
}

# XGBoost parameters - OPTIMIZED via Optuna (2025-11-29)
XGBOOST_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'tree_method': 'hist',
    'device': 'cuda' if CUDA_AVAILABLE else 'cpu',
    'max_depth': 13,
    'learning_rate': 0.00719,
    'subsample': 0.6413,
    'colsample_bytree': 0.6940,
    'colsample_bylevel': 0.7434,
    'min_child_weight': 80,
    'n_estimators': 1858,
    'reg_alpha': 0.00674,
    'reg_lambda': 1.19e-05,
    'gamma': 7.67e-06,
    'random_state': RANDOM_STATE,
    'verbosity': 0,
}

# CatBoost parameters - OPTIMIZED via Optuna (2025-11-29)
CATBOOST_PARAMS = {
    'loss_function': 'RMSE',
    'iterations': 521,
    'learning_rate': 0.0304,
    'depth': 7,
    'l2_leaf_reg': 2.12e-05,
    'bagging_temperature': 0.6653,
    'border_count': 111,
    'min_data_in_leaf': 32,
    'random_strength': 0.3568,
    'random_state': RANDOM_STATE,
    'verbose': False,
    'task_type': 'GPU' if CUDA_AVAILABLE else 'CPU',
    'devices': '0',
}

# Prophet parameters (minimal configuration)
PROPHET_PARAMS = {
    'yearly_seasonality': True,
    'weekly_seasonality': True,
    'daily_seasonality': False,
    'seasonality_mode': 'additive'
}

# =============================================================================
# ENSEMBLE CONFIGURATION
# =============================================================================

# Meta-learner parameters
META_LEARNER_PARAMS = {
    'alpha': 0.1,  # Ridge regularization
    'random_state': RANDOM_STATE
}

# Volume tiers for tiered ensembling
VOLUME_TIERS = {
    'low': (0, 10),      # 0-10 units per day
    'medium': (10, 50),  # 10-50 units per day
    'high': (50, float('inf'))  # 50+ units per day
}

# =============================================================================
# CONFORMAL PREDICTION CONFIGURATION
# =============================================================================

# Conformal prediction intervals
CONFIDENCE_LEVELS = [0.80, 0.95]

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

# Evaluation metrics
EVALUATION_METRICS = [
    'rmse', 'mae', 'mape', 'directional_accuracy',
    'wrmsse'  # Weighted Root Mean Squared Scaled Error (M5 competition metric)
]

# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

# Plot styling
PLOT_STYLE = 'default'
FIGURE_SIZE = (12, 8)
DPI = 150

# Color schemes
MODEL_COLORS = {
    'lightgbm': '#1f77b4',
    'xgboost': '#ff7f0e',
    'catboost': '#2ca02c',
    'prophet': '#d62728',
    'ensemble': '#9467bd'
}

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
