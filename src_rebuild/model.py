"""
M5 Forecasting Rebuild - Single LightGBM Model
Simple, explainable, no ensemble complexity
"""

import json
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error
from pathlib import Path

from .config import (
    LIGHTGBM_BASE_PARAMS, 
    OPTUNA_CONFIG, 
    HYPERPARAMETER_SPACE,
    OUTPUT_DIR,
    RANDOM_STATE
)


class M5Forecaster:
    """
    Single LightGBM forecasting model for M5 data.
    
    Features:
    - Optuna hyperparameter optimization
    - GPU support when available
    - Feature importance extraction
    - Simple, explainable predictions
    """
    
    def __init__(self):
        self.model: Optional[lgb.LGBMRegressor] = None
        self.best_params: Dict = {}
        self.feature_columns: List[str] = []
        self.optimization_history: List[Dict] = []
        self.feature_importance: Optional[pd.DataFrame] = None
        
    def optimize_hyperparameters(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_trials: int = None,
        timeout: int = None
    ) -> Dict:
        """
        Optimize hyperparameters using Optuna.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            n_trials: Number of optimization trials (default from config)
            timeout: Timeout in seconds (default from config)
            
        Returns:
            best_params: Best hyperparameters found
        """
        print("\n" + "=" * 60)
        print("PHASE 3: HYPERPARAMETER OPTIMIZATION (OPTUNA)")
        print("=" * 60)
        
        n_trials = n_trials or OPTUNA_CONFIG['n_trials']
        timeout = timeout or OPTUNA_CONFIG['timeout']
        
        print(f"Trials: {n_trials}")
        print(f"Timeout: {timeout/3600:.1f} hours")
        print(f"Training samples: {len(X_train):,}")
        print(f"Validation samples: {len(X_val):,}")
        
        self.feature_columns = list(X_train.columns)
        
        # Check GPU availability
        try:
            import torch
            gpu_available = torch.cuda.is_available()
            device = 'gpu' if gpu_available else 'cpu'
            print(f"Device: {device}")
        except ImportError:
            device = 'cpu'
            print("Device: cpu (PyTorch not available for GPU detection)")
        
        def objective(trial: optuna.Trial) -> float:
            """Optuna objective function."""
            params = {
                **LIGHTGBM_BASE_PARAMS,
                'device': device,
                'num_leaves': trial.suggest_int('num_leaves', *HYPERPARAMETER_SPACE['num_leaves']),
                'max_depth': trial.suggest_int('max_depth', *HYPERPARAMETER_SPACE['max_depth']),
                'learning_rate': trial.suggest_float('learning_rate', *HYPERPARAMETER_SPACE['learning_rate'], log=True),
                'n_estimators': trial.suggest_int('n_estimators', *HYPERPARAMETER_SPACE['n_estimators']),
                'min_child_samples': trial.suggest_int('min_child_samples', *HYPERPARAMETER_SPACE['min_child_samples']),
                'feature_fraction': trial.suggest_float('feature_fraction', *HYPERPARAMETER_SPACE['feature_fraction']),
                'bagging_fraction': trial.suggest_float('bagging_fraction', *HYPERPARAMETER_SPACE['bagging_fraction']),
                'bagging_freq': trial.suggest_int('bagging_freq', *HYPERPARAMETER_SPACE['bagging_freq']),
                'lambda_l1': trial.suggest_float('lambda_l1', *HYPERPARAMETER_SPACE['lambda_l1'], log=True),
                'lambda_l2': trial.suggest_float('lambda_l2', *HYPERPARAMETER_SPACE['lambda_l2'], log=True),
            }
            
            model = lgb.LGBMRegressor(**params)
            
            # Train with early stopping
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0)
                ]
            )
            
            # Predict and evaluate
            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            
            return rmse
        
        # Create study with pruning
        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=100)
        
        study = optuna.create_study(
            direction='minimize',
            sampler=sampler,
            pruner=pruner
        )
        
        # Optimize
        print("\nStarting optimization...")
        print("-" * 40)
        
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=True,
            callbacks=[self._optimization_callback]
        )
        
        # Store results
        self.best_params = {**LIGHTGBM_BASE_PARAMS, **study.best_params, 'device': device}
        
        print("\n" + "-" * 40)
        print(f"Best trial: {study.best_trial.number}")
        print(f"Best RMSE: {study.best_value:.4f}")
        print(f"\nBest parameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
        
        # Save best params
        params_file = OUTPUT_DIR / 'best_params.json'
        with open(params_file, 'w') as f:
            json.dump(self.best_params, f, indent=2, default=str)
        print(f"\n[OK] Best parameters saved to: {params_file}")
        
        return self.best_params
    
    def _optimization_callback(self, study: optuna.Study, trial: optuna.trial.FrozenTrial):
        """Callback to track optimization progress."""
        self.optimization_history.append({
            'trial': trial.number,
            'rmse': trial.value if trial.value else None,
            'params': trial.params
        })
        
        if trial.number % 10 == 0:
            rmse_str = f"{trial.value:.4f}" if trial.value else "N/A"
            print(f"Trial {trial.number}: RMSE = {rmse_str}")
    
    def train(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        params: Dict = None
    ) -> 'M5Forecaster':
        """
        Train the final model with best parameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional, for monitoring)
            y_val: Validation target (optional, for monitoring)
            params: Model parameters (uses best_params if not provided)
            
        Returns:
            self: Trained model instance
        """
        print("\n" + "=" * 60)
        print("PHASE 4: TRAINING FINAL MODEL")
        print("=" * 60)
        
        params = params or self.best_params
        if not params:
            raise ValueError("No parameters provided and no best_params from optimization")
        
        self.feature_columns = list(X_train.columns)
        
        print(f"Training samples: {len(X_train):,}")
        print(f"Features: {len(self.feature_columns)}")
        
        # Create and train model
        self.model = lgb.LGBMRegressor(**params)
        
        eval_set = [(X_val, y_val)] if X_val is not None else None
        callbacks = []
        if eval_set:
            callbacks = [
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=100)
            ]
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None
        )
        
        # Extract feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n[OK] Model trained successfully")
        print(f"Best iteration: {self.model.best_iteration_ if hasattr(self.model, 'best_iteration_') else 'N/A'}")
        
        # Save model
        model_file = OUTPUT_DIR / 'final_model.pkl'
        with open(model_file, 'wb') as f:
            pickle.dump(self, f)
        print(f"[OK] Model saved to: {model_file}")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with the trained model.
        
        Args:
            X: Features for prediction
            
        Returns:
            predictions: Model predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Ensure feature order matches training
        X_aligned = X[self.feature_columns]
        predictions = self.model.predict(X_aligned)
        
        # Clip negative predictions to 0 (sales can't be negative)
        predictions = np.clip(predictions, 0, None)
        
        return predictions
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance from the trained model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Feature importance DataFrame
        """
        if self.feature_importance is None:
            raise ValueError("Model not trained yet")
        
        return self.feature_importance.head(top_n)
    
    @classmethod
    def load(cls, filepath: Path) -> 'M5Forecaster':
        """Load a saved model."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


if __name__ == "__main__":
    # Test model (quick test with reduced trials)
    from data_loader import load_and_split_data
    from features import create_features_for_training, create_features_for_validation, get_feature_target_split
    
    print("Testing M5Forecaster...")
    
    # Load data
    train_df, val_df = load_and_split_data()
    
    # Create features
    train_features, feature_cols = create_features_for_training(train_df)
    val_features = create_features_for_validation(val_df, train_df, feature_cols)
    
    # Get X, y splits
    X_train, y_train = get_feature_target_split(train_features, feature_cols)
    X_val, y_val = get_feature_target_split(val_features, feature_cols)
    
    # Quick optimization test (5 trials)
    model = M5Forecaster()
    model.optimize_hyperparameters(X_train, y_train, X_val, y_val, n_trials=5, timeout=300)
    
    # Train final model
    model.train(X_train, y_train, X_val, y_val)
    
    # Test prediction
    predictions = model.predict(X_val)
    print(f"\nPredictions shape: {predictions.shape}")
    print(f"Prediction range: {predictions.min():.2f} to {predictions.max():.2f}")
    
    print("\n[OK] Model test complete!")

