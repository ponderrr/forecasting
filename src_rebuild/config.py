"""
M5 Forecasting Rebuild Configuration
Clean architecture with 80/20 split and no data leakage
"""

from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "weekly" / "weekly_sampled.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "rebuild_overnight"
SLIDES_DIR = OUTPUT_DIR / "slides"

# Create directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SLIDES_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATA SPLIT CONFIGURATION - 80/20 SPLIT
# =============================================================================

TOTAL_WEEKS = 274  # Total weeks in dataset
TRAIN_WEEKS = 214  # 80% for training (weeks 0-213)
VAL_WEEKS = 54     # 20% for validation (weeks 214-267)
# Note: Some weeks may be reserved for feature warm-up

# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

# Lag features (in weeks)
LAG_FEATURES = [1, 2, 3, 4, 8, 12, 26, 52]

# Rolling window features (in weeks)
ROLLING_WINDOWS = [4, 8, 13, 26, 52]

# Maximum lag - determines how many weeks we need for feature warm-up
MAX_LAG = max(LAG_FEATURES + ROLLING_WINDOWS)  # 52 weeks

# Feature columns that will be created
FEATURE_COLS = (
    [f'lag_{lag}w' for lag in LAG_FEATURES] +
    [f'roll_mean_{w}w' for w in ROLLING_WINDOWS] +
    [f'roll_std_{w}w' for w in ROLLING_WINDOWS] +
    [f'roll_min_{w}w' for w in ROLLING_WINDOWS] +
    [f'roll_max_{w}w' for w in ROLLING_WINDOWS] +
    ['week_of_year', 'month', 'year', 'trend']
)

# =============================================================================
# MODEL CONFIGURATION - SINGLE LIGHTGBM
# =============================================================================

RANDOM_STATE = 42

# Base LightGBM parameters
LIGHTGBM_BASE_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'verbose': -1,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
}

# =============================================================================
# OPTUNA HYPERPARAMETER OPTIMIZATION
# =============================================================================

OPTUNA_CONFIG = {
    'n_trials': 100,
    'timeout': 4 * 3600,  # 4 hours
    'direction': 'minimize',
    'sampler_seed': RANDOM_STATE,
}

# Hyperparameter search space
HYPERPARAMETER_SPACE = {
    'num_leaves': (20, 150),
    'max_depth': (3, 12),
    'learning_rate': (0.005, 0.1),  # log scale
    'n_estimators': (100, 2000),
    'min_child_samples': (5, 100),
    'feature_fraction': (0.5, 1.0),
    'bagging_fraction': (0.5, 1.0),
    'bagging_freq': (1, 7),
    'lambda_l1': (1e-8, 10.0),  # log scale
    'lambda_l2': (1e-8, 10.0),  # log scale
}

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

EVALUATION_METRICS = ['rmse', 'mae', 'mape', 'directional_accuracy', 'r2']

# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

FIGURE_SIZE = (12, 8)
DPI = 150

# Color scheme
COLORS = {
    'train': '#2196F3',      # Blue
    'val': '#FF5722',        # Orange
    'actual': '#4CAF50',     # Green
    'predicted': '#9C27B0',  # Purple
    'primary': '#1976D2',
    'secondary': '#F57C00',
    'accent': '#7B1FA2',
}

