"""
M5 Forecasting Model Training
Train LightGBM, XGBoost, CatBoost, and Prophet models for middle-out approach
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
import pickle
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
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
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet not available")

from .config import (
    FEATURES_DIR, MIDDLE_OUT_DIR, LIGHTGBM_PARAMS, XGBOOST_PARAMS,
    CATBOOST_PARAMS, PROPHET_PARAMS, EARLY_STOPPING_ROUNDS, TRAIN_END_DAY,
    VAL_START_DAY
)

def load_hierarchy_features() -> pd.DataFrame:
    """Load features for hierarchical aggregates"""
    print("Loading hierarchy features...")
    features_df = pl.read_parquet(FEATURES_DIR / 'features_store_category.parquet').to_pandas()
    print(f"Loaded features shape: {features_df.shape}")
    return features_df

def prepare_training_data(features_df: pd.DataFrame, series_id: str,
                         prediction_horizon: int = 28) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare train/validation data for a specific series"""
    # Filter for this series
    series_data = features_df[features_df['series_id'] == series_id].copy()

    # Sort by day
    series_data = series_data.sort_values('day')

    # Define feature columns (exclude target and metadata)
    exclude_cols = ['series_id', 'd', 'day', 'date', 'sales']
    feature_cols = [col for col in series_data.columns if col not in exclude_cols]

    # Create training data (up to TRAIN_END_DAY - prediction_horizon)
    train_end = TRAIN_END_DAY - prediction_horizon
    train_data = series_data[series_data['day'] <= train_end].copy()

    # Create validation data (next prediction_horizon days)
    val_start = train_end + 1
    val_end = TRAIN_END_DAY
    val_data = series_data[(series_data['day'] >= val_start) & (series_data['day'] <= val_end)].copy()

    # Split features and targets
    X_train = train_data[feature_cols]
    y_train = train_data['sales']
    X_val = val_data[feature_cols]
    y_val = val_data['sales']

    return X_train, X_val, y_train, y_val

def train_lightgbm(X_train: pd.DataFrame, X_val: pd.DataFrame,
                  y_train: pd.Series, y_val: pd.Series) -> lgb.Booster:
    """Train LightGBM model"""
    if not LIGHTGBM_AVAILABLE:
        raise ImportError("LightGBM not available")

    print("Training LightGBM...")

    # Create datasets
    train_dataset = lgb.Dataset(X_train, y_train)
    val_dataset = lgb.Dataset(X_val, y_val, reference=train_dataset)

    # Train model
    model = lgb.train(
        LIGHTGBM_PARAMS,
        train_dataset,
        num_boost_round=1000,
        valid_sets=[train_dataset, val_dataset],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS),
            lgb.log_evaluation(100)
        ]
    )

    return model

def train_xgboost(X_train: pd.DataFrame, X_val: pd.DataFrame,
                 y_train: pd.Series, y_val: pd.Series) -> xgb.Booster:
    """Train XGBoost model"""
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not available")

    print("Training XGBoost...")

    # Create DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    # Train model
    model = xgb.train(
        XGBOOST_PARAMS,
        dtrain,
        num_boost_round=1000,
        evals=[(dtrain, 'train'), (dval, 'valid')],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=100
    )

    return model

def train_catboost(X_train: pd.DataFrame, X_val: pd.DataFrame,
                  y_train: pd.Series, y_val: pd.Series) -> cb.CatBoostRegressor:
    """Train CatBoost model"""
    if not CATBOOST_AVAILABLE:
        raise ImportError("CatBoost not available")

    print("Training CatBoost...")

    # Create Pool objects
    train_pool = cb.Pool(X_train, y_train)
    val_pool = cb.Pool(X_val, y_val)

    # Train model
    model = cb.CatBoostRegressor(**CATBOOST_PARAMS)
    model.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose=100
    )

    return model

def train_prophet(X_train: pd.DataFrame, X_val: pd.DataFrame,
                 y_train: pd.Series, y_val: pd.Series,
                 series_data: pd.DataFrame) -> Prophet:
    """Train Prophet model"""
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet not available")

    print("Training Prophet...")

    # Get train days from the series data
    train_end = TRAIN_END_DAY - 28  # prediction horizon
    train_data = series_data[series_data['day'] <= train_end].copy()
    train_data = train_data.sort_values('day')
    
    # Prepare data for Prophet (needs 'ds' and 'y' columns)
    train_prophet_df = pd.DataFrame({
        'ds': pd.to_datetime(train_data['date']),
        'y': train_data['sales'].values
    })

    # Train model
    model = Prophet(**PROPHET_PARAMS)
    model.fit(train_prophet_df)

    return model

def generate_predictions(model, model_type: str, X_val: pd.DataFrame,
                        val_dates: pd.Series) -> pd.DataFrame:
    """Generate predictions for validation period"""
    if model_type == 'prophet':
        # Prophet prediction
        future = pd.DataFrame({'ds': val_dates})
        forecast = model.predict(future)
        predictions = forecast['yhat'].values
    elif model_type == 'xgboost':
        # XGBoost requires DMatrix
        dval = xgb.DMatrix(X_val)
        predictions = model.predict(dval)
    else:
        # LightGBM and CatBoost can predict directly on DataFrame
        predictions = model.predict(X_val)

    return pd.DataFrame({
        'date': val_dates,
        'predicted_sales': predictions
    })

def save_model(model, model_path: Path) -> None:
    """Save trained model"""
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(model, 'save_model'):
        # LightGBM, XGBoost, CatBoost
        model.save_model(str(model_path))
    else:
        # Prophet or other sklearn-like models
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

def save_predictions(predictions: pd.DataFrame, predictions_path: Path) -> None:
    """Save model predictions"""
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    pl.from_pandas(predictions).write_parquet(predictions_path)

def train_models_for_series(series_id: str, features_df: pd.DataFrame) -> None:
    """Train all models for a specific series"""
    print(f"\n=== Training models for series: {series_id} ===")

    try:
        # Prepare data
        X_train, X_val, y_train, y_val = prepare_training_data(features_df, series_id)

        if len(X_train) == 0 or len(X_val) == 0:
            print(f"Skipping {series_id} - insufficient data")
            return

        print(f"Training data shape: {X_train.shape}, Validation data shape: {X_val.shape}")

        # Get validation dates for predictions
        series_data = features_df[features_df['series_id'] == series_id]
        val_data = series_data[series_data['day'] >= VAL_START_DAY]
        val_dates = val_data['date']

        # Create series directory
        series_dir = MIDDLE_OUT_DIR / series_id
        series_dir.mkdir(parents=True, exist_ok=True)

        # Train models
        models_to_train = []

        if LIGHTGBM_AVAILABLE:
            try:
                lgb_model = train_lightgbm(X_train, X_val, y_train, y_val)
                models_to_train.append(('lightgbm', lgb_model))
            except Exception as e:
                print(f"LightGBM training failed: {e}")

        if XGBOOST_AVAILABLE:
            try:
                xgb_model = train_xgboost(X_train, X_val, y_train, y_val)
                models_to_train.append(('xgboost', xgb_model))
            except Exception as e:
                print(f"XGBoost training failed: {e}")

        if CATBOOST_AVAILABLE:
            try:
                cb_model = train_catboost(X_train, X_val, y_train, y_val)
                models_to_train.append(('catboost', cb_model))
            except Exception as e:
                print(f"CatBoost training failed: {e}")

        if PROPHET_AVAILABLE:
            try:
                prophet_model = train_prophet(X_train, X_val, y_train, y_val, series_data)
                models_to_train.append(('prophet', prophet_model))
            except Exception as e:
                print(f"Prophet training failed: {e}")

        # Save models and generate predictions
        for model_name, model in models_to_train:
            print(f"Saving {model_name} model...")

            # Save model
            model_path = series_dir / f"{model_name}.pkl"
            save_model(model, model_path)

            # Generate and save predictions
            predictions = generate_predictions(model, model_name, X_val, val_dates)
            predictions_path = series_dir / "val_predictions.parquet"
            save_predictions(predictions, predictions_path)

        print(f"Completed training for {series_id}")

    except Exception as e:
        print(f"Error training models for {series_id}: {e}")
        raise

def main():
    """Main middle-out training pipeline"""
    print("=== PHASE 5: MIDDLE-OUT TRAINING ===")

    try:
        # Load hierarchy features
        features_df = load_hierarchy_features()

        # Get unique series IDs
        series_ids = features_df['series_id'].unique()
        print(f"Found {len(series_ids)} series to train")

        # Train models for each series
        for i, series_id in enumerate(series_ids, 1):
            print(f"\nProgress: {i}/{len(series_ids)} series")
            train_models_for_series(series_id, features_df)

            # Memory cleanup
            gc.collect()

        print("\nMiddle-out training completed!")
        print(f"Trained models for {len(series_ids)} series")
        print("Each series has 4 models: LightGBM, XGBoost, CatBoost, Prophet")

    except Exception as e:
        print(f"Error in middle-out training: {e}")
        raise

if __name__ == "__main__":
    main()
