"""
M5 Forecasting Hyperparameter Optimization
Uses Optuna for Bayesian optimization with GPU acceleration
Designed to run overnight (8-12 hours)

This script:
1. Loads feature data with proper parquet handling
2. Runs Optuna optimization for LightGBM, XGBoost, and CatBoost
3. Saves best parameters and full optimization history
4. Automatically retrains models with best parameters
"""
import gc
import pickle
import warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import torch
import json
import traceback

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Paths
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
FEATURES_DIR = PROJECT_DIR / 'data' / 'features'
MODELS_DIR = PROJECT_DIR / 'models'
OUTPUTS_DIR = PROJECT_DIR / 'outputs'
OPTUNA_DIR = PROJECT_DIR / 'optuna_results'
OPTUNA_DIR.mkdir(exist_ok=True)

# GPU check
GPU_AVAILABLE = torch.cuda.is_available()
print(f"GPU Available: {GPU_AVAILABLE}")
if GPU_AVAILABLE:
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Config - adjusted for overnight run
N_TRIALS = 150  # Per model - total ~450 trials overnight
TIMEOUT_HOURS = 10  # Max runtime
SAMPLE_SIZE = 75  # Use subset of products for faster optimization
PRODUCTS_PER_EVAL = 30  # Products per trial evaluation (for speed)


def load_features_safe():
    """Load features parquet with proper handling for dictionary columns"""
    print("Loading features...")
    
    feature_file = FEATURES_DIR / 'sampled_features_all.parquet'
    if not feature_file.exists():
        # Try alternative names
        alternatives = list(FEATURES_DIR.glob('*sampled*.parquet'))
        if alternatives:
            feature_file = alternatives[0]
        else:
            raise FileNotFoundError("No feature files found!")
    
    # Load with pyarrow and handle dictionary columns
    table = pq.read_table(feature_file)
    
    # Cast dictionary columns to strings
    dict_cols = ['id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    for col in dict_cols:
        if col in table.schema.names:
            idx = table.schema.get_field_index(col)
            arr = table.column(col).cast(pa.large_string())
            table = table.set_column(idx, col, arr)
    
    df = table.to_pandas()
    print(f"Loaded features: {df.shape}")
    return df


class M5Hyperoptimizer:
    def __init__(self):
        self.features_df = None
        self.best_params = {}
        self.optimization_history = {}
        self.sample_products = None
        self.feature_cols = None
        
    def load_data(self):
        """Load feature data"""
        self.features_df = load_features_safe()
        
        # Create series_id if not present
        if 'series_id' not in self.features_df.columns:
            if 'id' in self.features_df.columns:
                self.features_df['series_id'] = self.features_df['id']
            else:
                # Create from item_id and store_id
                self.features_df['series_id'] = (
                    self.features_df['item_id'].astype(str) + '_' + 
                    self.features_df['store_id'].astype(str)
                )
        
        # Get sample of products for optimization
        all_products = self.features_df['series_id'].unique()
        np.random.seed(42)
        self.sample_products = np.random.choice(
            all_products, min(SAMPLE_SIZE, len(all_products)), replace=False
        )
        print(f"Using {len(self.sample_products)} products for optimization")
        
        # Pre-compute feature columns
        self.feature_cols = self.get_feature_columns()
        print(f"Using {len(self.feature_cols)} features")
        
    def get_feature_columns(self):
        """Get numeric feature column names"""
        exclude = ['series_id', 'id', 'd', 'date', 'sales', 'item_id', 'store_id', 
                   'cat_id', 'dept_id', 'state_id', 'volume_tier', 'wm_yr_wk']
        numeric_types = ['int16', 'int32', 'int64', 'float32', 'float64']
        return [c for c in self.features_df.columns 
                if c not in exclude and self.features_df[c].dtype.name in numeric_types]
    
    def prepare_data_for_product(self, product_id):
        """Prepare train/val data for a single product"""
        df = self.features_df[self.features_df['series_id'] == product_id].copy()
        
        # Sort by day
        if 'd' in df.columns:
            # Extract day number from 'd_XXXX' format
            if df['d'].dtype == 'object':
                df['day_num'] = df['d'].str.extract(r'(\d+)').astype(int)
            else:
                df['day_num'] = df['d']
        elif 'day' in df.columns:
            df['day_num'] = df['day']
        else:
            df['day_num'] = range(len(df))
        
        df = df.sort_values('day_num')
        
        # Split: last 28 days for validation
        max_day = df['day_num'].max()
        train = df[df['day_num'] <= max_day - 28]
        val = df[df['day_num'] > max_day - 28]
        
        X_train = train[self.feature_cols].fillna(0).astype(np.float32)
        y_train = train['sales'].values.astype(np.float32)
        X_val = val[self.feature_cols].fillna(0).astype(np.float32)
        y_val = val['sales'].values.astype(np.float32)
        
        return X_train, y_train, X_val, y_val
    
    def calculate_directional_accuracy(self, y_true, y_pred):
        """Calculate directional accuracy"""
        if len(y_true) < 2:
            return 0.5
        true_dir = np.diff(y_true) > 0
        pred_dir = np.diff(y_pred) > 0
        return np.mean(true_dir == pred_dir)
    
    def evaluate_on_products(self, model_class, params, model_type):
        """Evaluate a model configuration on sample products"""
        scores = []
        dir_accs = []
        
        # Use subset for speed
        eval_products = np.random.choice(
            self.sample_products, 
            min(PRODUCTS_PER_EVAL, len(self.sample_products)),
            replace=False
        )
        
        for product_id in eval_products:
            try:
                X_train, y_train, X_val, y_val = self.prepare_data_for_product(product_id)
                
                if len(X_train) < 50 or len(X_val) < 7:
                    continue
                
                if model_type == 'lightgbm':
                    model = lgb.LGBMRegressor(**params)
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        callbacks=[lgb.early_stopping(50, verbose=False)]
                    )
                elif model_type == 'xgboost':
                    model = xgb.XGBRegressor(**params)
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        verbose=False
                    )
                elif model_type == 'catboost':
                    model = CatBoostRegressor(**params)
                    model.fit(
                        X_train, y_train,
                        eval_set=(X_val, y_val),
                        early_stopping_rounds=50,
                        verbose=False
                    )
                
                preds = model.predict(X_val)
                preds = np.clip(preds, 0, None)  # Sales can't be negative
                
                rmse = np.sqrt(mean_squared_error(y_val, preds))
                dir_acc = self.calculate_directional_accuracy(y_val, preds)
                
                scores.append(rmse)
                dir_accs.append(dir_acc)
                
                del model
                
            except Exception as e:
                continue
        
        gc.collect()
        
        if not scores:
            return float('inf'), 0.5
        
        return np.mean(scores), np.mean(dir_accs)
    
    def objective_lightgbm(self, trial):
        """Optuna objective for LightGBM"""
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'n_jobs': -1,
            'device': 'cpu',
            'random_state': 42,
            
            # Hyperparameters to tune
            'num_leaves': trial.suggest_int('num_leaves', 15, 255),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
        }
        
        mean_rmse, mean_dir_acc = self.evaluate_on_products(lgb.LGBMRegressor, params, 'lightgbm')
        
        # Combined objective: minimize RMSE while maximizing directional accuracy
        # Subtract directional accuracy bonus to make it minimization
        combined = mean_rmse - (mean_dir_acc * 2.0)
        
        trial.set_user_attr('rmse', mean_rmse)
        trial.set_user_attr('dir_acc', mean_dir_acc)
        
        return combined
    
    def objective_xgboost(self, trial):
        """Optuna objective for XGBoost"""
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'tree_method': 'hist',
            'device': 'cuda' if GPU_AVAILABLE else 'cpu',
            'verbosity': 0,
            'random_state': 42,
            
            # Hyperparameters to tune
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
            'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
        }
        
        mean_rmse, mean_dir_acc = self.evaluate_on_products(xgb.XGBRegressor, params, 'xgboost')
        
        combined = mean_rmse - (mean_dir_acc * 2.0)
        
        trial.set_user_attr('rmse', mean_rmse)
        trial.set_user_attr('dir_acc', mean_dir_acc)
        
        return combined
    
    def objective_catboost(self, trial):
        """Optuna objective for CatBoost"""
        params = {
            'loss_function': 'RMSE',
            'task_type': 'GPU' if GPU_AVAILABLE else 'CPU',
            'devices': '0',
            'verbose': False,
            'random_state': 42,
            
            # Hyperparameters to tune
            'depth': trial.suggest_int('depth', 4, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 10.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_strength': trial.suggest_float('random_strength', 1e-8, 10.0, log=True),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'iterations': trial.suggest_int('iterations', 100, 2000),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 100),
        }
        
        mean_rmse, mean_dir_acc = self.evaluate_on_products(CatBoostRegressor, params, 'catboost')
        
        combined = mean_rmse - (mean_dir_acc * 2.0)
        
        trial.set_user_attr('rmse', mean_rmse)
        trial.set_user_attr('dir_acc', mean_dir_acc)
        
        return combined
    
    def run_optimization(self):
        """Run full hyperparameter optimization"""
        print("=" * 60)
        print("M5 HYPERPARAMETER OPTIMIZATION")
        print(f"Started: {datetime.now()}")
        print(f"Timeout: {TIMEOUT_HOURS} hours")
        print(f"Trials per model: {N_TRIALS}")
        print("=" * 60)
        
        self.load_data()
        
        timeout_per_model = (TIMEOUT_HOURS * 3600) // 3  # Split time among 3 models
        
        # =========================================
        # OPTIMIZE LIGHTGBM
        # =========================================
        print("\n" + "=" * 40)
        print("OPTIMIZING LIGHTGBM")
        print("=" * 40)
        
        try:
            study_lgb = optuna.create_study(
                direction='minimize',
                sampler=TPESampler(seed=42),
                study_name='lightgbm_optimization'
            )
            study_lgb.optimize(
                self.objective_lightgbm,
                n_trials=N_TRIALS,
                timeout=timeout_per_model,
                show_progress_bar=True,
                catch=(Exception,)
            )
            
            self.best_params['lightgbm'] = study_lgb.best_params
            self.optimization_history['lightgbm'] = [
                {'trial': t.number, 'value': t.value, 'rmse': t.user_attrs.get('rmse'), 
                 'dir_acc': t.user_attrs.get('dir_acc'), 'params': t.params}
                for t in study_lgb.trials if t.value is not None
            ]
            
            best_rmse = study_lgb.best_trial.user_attrs.get('rmse', 'N/A')
            best_dir_acc = study_lgb.best_trial.user_attrs.get('dir_acc', 'N/A')
            print(f"\n✓ Best LightGBM RMSE: {best_rmse}")
            print(f"✓ Best LightGBM Dir Acc: {best_dir_acc}")
            
        except Exception as e:
            print(f"LightGBM optimization error: {e}")
            traceback.print_exc()
        
        gc.collect()
        if GPU_AVAILABLE:
            torch.cuda.empty_cache()
        
        # =========================================
        # OPTIMIZE XGBOOST
        # =========================================
        print("\n" + "=" * 40)
        print("OPTIMIZING XGBOOST (GPU)")
        print("=" * 40)
        
        try:
            study_xgb = optuna.create_study(
                direction='minimize',
                sampler=TPESampler(seed=42),
                study_name='xgboost_optimization'
            )
            study_xgb.optimize(
                self.objective_xgboost,
                n_trials=N_TRIALS,
                timeout=timeout_per_model,
                show_progress_bar=True,
                catch=(Exception,)
            )
            
            self.best_params['xgboost'] = study_xgb.best_params
            self.optimization_history['xgboost'] = [
                {'trial': t.number, 'value': t.value, 'rmse': t.user_attrs.get('rmse'),
                 'dir_acc': t.user_attrs.get('dir_acc'), 'params': t.params}
                for t in study_xgb.trials if t.value is not None
            ]
            
            best_rmse = study_xgb.best_trial.user_attrs.get('rmse', 'N/A')
            best_dir_acc = study_xgb.best_trial.user_attrs.get('dir_acc', 'N/A')
            print(f"\n✓ Best XGBoost RMSE: {best_rmse}")
            print(f"✓ Best XGBoost Dir Acc: {best_dir_acc}")
            
        except Exception as e:
            print(f"XGBoost optimization error: {e}")
            traceback.print_exc()
        
        gc.collect()
        if GPU_AVAILABLE:
            torch.cuda.empty_cache()
        
        # =========================================
        # OPTIMIZE CATBOOST
        # =========================================
        print("\n" + "=" * 40)
        print("OPTIMIZING CATBOOST (GPU)")
        print("=" * 40)
        
        try:
            study_cb = optuna.create_study(
                direction='minimize',
                sampler=TPESampler(seed=42),
                study_name='catboost_optimization'
            )
            study_cb.optimize(
                self.objective_catboost,
                n_trials=N_TRIALS,
                timeout=timeout_per_model,
                show_progress_bar=True,
                catch=(Exception,)
            )
            
            self.best_params['catboost'] = study_cb.best_params
            self.optimization_history['catboost'] = [
                {'trial': t.number, 'value': t.value, 'rmse': t.user_attrs.get('rmse'),
                 'dir_acc': t.user_attrs.get('dir_acc'), 'params': t.params}
                for t in study_cb.trials if t.value is not None
            ]
            
            best_rmse = study_cb.best_trial.user_attrs.get('rmse', 'N/A')
            best_dir_acc = study_cb.best_trial.user_attrs.get('dir_acc', 'N/A')
            print(f"\n✓ Best CatBoost RMSE: {best_rmse}")
            print(f"✓ Best CatBoost Dir Acc: {best_dir_acc}")
            
        except Exception as e:
            print(f"CatBoost optimization error: {e}")
            traceback.print_exc()
        
        # Save results
        self.save_results()
        
        print("\n" + "=" * 60)
        print("OPTIMIZATION COMPLETE")
        print(f"Finished: {datetime.now()}")
        print("=" * 60)
        
        return self.best_params
    
    def save_results(self):
        """Save optimization results"""
        # Save best params as pickle
        with open(OPTUNA_DIR / 'best_params.pkl', 'wb') as f:
            pickle.dump(self.best_params, f)
        
        # Save as JSON for readability
        with open(OPTUNA_DIR / 'best_params.json', 'w') as f:
            # Convert numpy types to Python types for JSON
            params_json = {}
            for model, params in self.best_params.items():
                params_json[model] = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                                       for k, v in params.items()}
            json.dump(params_json, f, indent=2)
        
        # Save as readable text
        with open(OPTUNA_DIR / 'best_params.txt', 'w') as f:
            f.write("M5 HYPERPARAMETER OPTIMIZATION RESULTS\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write("=" * 60 + "\n\n")
            
            for model, params in self.best_params.items():
                f.write(f"\n{model.upper()} BEST PARAMS:\n")
                f.write("-" * 40 + "\n")
                for k, v in sorted(params.items()):
                    f.write(f"  {k}: {v}\n")
        
        # Save optimization history
        with open(OPTUNA_DIR / 'optimization_history.pkl', 'wb') as f:
            pickle.dump(self.optimization_history, f)
        
        print(f"\n✓ Results saved to: {OPTUNA_DIR}")
        print(f"  - best_params.pkl")
        print(f"  - best_params.json")
        print(f"  - best_params.txt")
        print(f"  - optimization_history.pkl")


def main():
    """Main entry point"""
    print("\n" + "=" * 60)
    print("M5 OVERNIGHT HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)
    print(f"\nStarted at: {datetime.now()}")
    print(f"GPU: {GPU_AVAILABLE}")
    print(f"Trials per model: {N_TRIALS}")
    print(f"Sample products: {SAMPLE_SIZE}")
    print(f"Timeout: {TIMEOUT_HOURS} hours")
    print("\n" + "=" * 60)
    
    optimizer = M5Hyperoptimizer()
    best_params = optimizer.run_optimization()
    
    print("\n" + "=" * 60)
    print("BEST PARAMETERS FOUND")
    print("=" * 60)
    for model, params in best_params.items():
        print(f"\n{model.upper()}:")
        for k, v in sorted(params.items()):
            print(f"  {k}: {v}")
    
    print("\n" + "=" * 60)
    print("NEXT: Run retrain_with_best_params.py")
    print("=" * 60)


if __name__ == "__main__":
    main()

